r"""Competing causes in the discrete-time hazard regression: lives counted
in whole units (landings, cycles, shots), each ending from one of several
causes, with covariates on the hazard of each cause.

At count ``k`` a unit still working fails from cause ``j`` with
probability :math:`h_j(k \mid z)`, its cause-specific hazard, or
survives. With :math:`\eta_j = \alpha_{jk} + \beta_j' z` two joint models
are fitted:

- ``link="logit"``, the baseline-category (multinomial) logit,
  :math:`h_j = e^{\eta_j} / (1 + \sum_l e^{\eta_l})`: a coefficient is the
  log of the factor on the odds of failing from ``j`` against surviving;
- ``link="cloglog"``, grouped proportional hazards, :math:`h_j =
  (e^{\eta_j} / \Lambda)(1 - e^{-\Lambda})` with :math:`\Lambda = \sum_l
  e^{\eta_l}`: what a continuous life with proportional cause-specific
  hazards gives when it is seen in whole counts and the causes' hazards
  keep one ratio to each other within a count. A coefficient is a log
  cause-specific hazard ratio.

With one cause each is :class:`~surpyval.DiscreteTimeRegression` with that
link. The likelihood is a product of multinomial trials, one per count at
risk, and holds every cause's parameters: a binomial regression per cause,
the other causes' failures taken as survivals, is not it.

The likelihood and the incidences are in :mod:`~surpyval.univariate.
competing_risks.regression._discrete_time_engine`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.check import bound_as_asked, warn_unsettled
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.serialisation import (
    FLOATS,
    INTS,
    LIST,
    TOLIST,
    Codec,
    Field,
    declared_to_dict,
)
from surpyval.univariate.competing_risks.labels import (
    label_mask,
    ordered_labels,
)
from surpyval.univariate.discrete_time_parts import (
    BASELINES,
    BOUND_SIDES,
    CB_METHODS,
    CORNERS,
    MAX_ITER,
    CountModelMixin,
    as_count_rows,
    count_covariates,
    pick_side,
    profile_ends,
)
from surpyval.univariate.discrete_time_tvc import UNIT_IDS, unit_rows
from surpyval.univariate.regression._aliasing import (
    dataframe_covariates,
    fit_columns,
)
from surpyval.univariate.trials_maximum import state, warn_state
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.data_json import label, label_back
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import (
    accepts_surpyval_data,
    covariates_optional,
)
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    check_c_and_e,
    unknown_cause_error,
    validate_cif_event,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
    who_takes,
)

from ._discrete_time_engine import Design, Fit, Path, remembered

__all__ = ["DiscreteTimeCompetingRisks", "DiscreteTimeCompetingRisksModel"]

#: The links that have a joint model of the causes.
LINKS = ("cloglog", "logit")
_ON = ("cif", "sf", "ff", "Hf", "hf")
_ON_ALIASES = {"R": "sf", "F": "ff"}
#: The causes' labels, as JSON keeps them.
_LABELS = Codec(
    lambda causes: [label(v) for v in causes],
    lambda causes: [label_back(v) for v in causes],
)


# ---------------------------------------------------------------------------
# The scales the bounds are worked out on
# ---------------------------------------------------------------------------


def _logit(v: Any) -> tuple[Any, Any, Any]:
    """``log(v / (1 - v))`` of a probability, with its derivatives."""
    d = 1.0 / (v * (1.0 - v))
    return np.log(v) - np.log1p(-v), d, (2.0 * v - 1.0) * d * d


def _cloglog(v: Any) -> tuple[Any, Any, Any]:
    """``log(-log(1 - v))`` of a probability, with its derivatives."""
    H, a = -np.log1p(-v), 1.0 / (1.0 - v)
    d = a / H
    return np.log(H), d, a * a / H - d * d


def _log(v: Any) -> tuple[Any, Any, Any]:
    """``log v`` of a cumulative hazard, with its derivatives."""
    return np.log(v), 1.0 / v, -1.0 / (v * v)


def _logit_of_H(v: Any) -> tuple[Any, Any, Any]:
    """The logit of ``1 - exp(-v)``, ``v`` a cumulative hazard."""
    p = -np.expm1(-v)
    return np.log(p) + v, 1.0 / p, -np.exp(-v) / (p * p)


def _expit(t: Any) -> Any:
    from scipy.special import expit

    return expit(t)


def _uncloglog(t: Any) -> Any:
    return -np.expm1(-np.exp(t))


class _Target:
    """What ``cb`` bounds: a cause's incidence (``cause`` its number) or
    the cumulative hazard of all (``None``), the scale the bound is worked
    out on, and the function asked for from that scale, which falls as it
    rises where ``falls``. ``step`` is for an incidence's step on the last
    count."""

    def __init__(
        self,
        cause: int | None,
        scale: Callable[[Any], tuple[Any, Any, Any]],
        back: Callable[[Any], Any],
        falls: bool = False,
        step: bool = False,
    ) -> None:
        self.cause, self.scale = cause, scale
        self.back, self.falls, self.step = back, falls, step

    def psi(self, H: npt.NDArray, F: npt.NDArray) -> npt.NDArray:
        """The bounded quantity on its scale, from the cumulative hazards
        and the causes' incidences."""
        v = H if self.cause is None else F[:, self.cause]
        with np.errstate(all="ignore"):
            out = self.scale(v)[0]
        top = np.inf if self.cause is None else 1.0
        return np.where(v == 0, -np.inf, np.where(v == top, np.inf, out))


def _target(on: str, cause: int | None, link: str) -> _Target:
    logit = link == "logit"
    if on in ("cif", "iif"):
        return _Target(cause, _logit, _expit, step=on == "iif")
    if on == "hf":
        back = _expit if logit else _uncloglog
        if cause is None:
            return _Target(None, _logit_of_H if logit else _log, back)
        return _Target(cause, _logit if logit else _cloglog, back)
    if on == "sf":
        return _Target(None, _log, lambda t: np.exp(-np.exp(t)), falls=True)
    return _Target(None, _log, np.exp if on == "Hf" else _uncloglog)


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------


@names_its_missing_bounds
class DiscreteTimeCompetingRisksModel(CountModelMixin):
    r"""A fitted discrete-time competing-risks regression: from
    :meth:`DiscreteTimeCompetingRisks.fit`, ``fit_from_df`` or
    ``fit_tvc``.

    ``cif(x, Z, event)`` is the probability of having failed from a cause
    by count ``x`` with the other causes at work, and ``hf(x, Z, event)``
    the cause's hazard on a count; ``sf``, ``ff``, ``Hf``, ``hf`` and
    ``df`` without an ``event`` are those of a failure of any cause.
    Counts and covariate rows pair as on every regression model (one row
    for every count, or one count for every row).

    Attributes
    ----------
    causes : list
        The causes, in sorted order.
    link : str
        ``"cloglog"`` (grouped proportional hazards) or ``"logit"`` (the
        baseline-category logit).
    baseline : str
        ``"free"``, ``"constant"`` or ``"log"``.
    params : numpy.ndarray
        Cause by cause, its baseline's coefficients and then one per
        covariate column (``nan`` for an aliased one).
    parameter_names : list of str
        The names of :attr:`params`: ``"<cause>: alpha_<k>"`` (a free
        baseline's, for each count the cause has a failure on),
        ``"<cause>: alpha"``, ``"<cause>: gamma"``, and
        ``"<cause>: <column>"``. On a count where every unit at risk
        failed, from more than one cause, the hazard is 1 and only the
        differences between the causes are estimated: ``"<cause> - <first
        cause>: alpha_<k>"``.
    alpha : numpy.ndarray
        A free baseline's :math:`\alpha_{jk}`, one row per cause and one
        column per count from 1 to the last with a unit at risk: ``-inf``
        where the cause has no failure (its hazard there is 0), ``inf`` on
        a count where every unit at risk failed.
    beta : numpy.ndarray
        The coefficients, one row per cause and one column per covariate
        (``nan`` for an aliased one).
    aliased : numpy.ndarray
        The columns of ``Z`` whose coefficient the data do not determine
        for some cause.
    maximum : str
        ``"verified"``: proven to be the maximum. (The likelihood is concave,
        and data on which it has no finite maximum are refused.)
        ``"not proven"`` where the rounding is too coarse for the proof.
    maximum_gap : float or None
        The most the log-likelihood can be below its maximum, at most
        0.000001; ``None`` where there is no proof.
    is_tvc : bool
        Whether the covariates change over the counts
        (:meth:`DiscreteTimeCompetingRisks.fit_tvc`).
    tvc_subject_ids : numpy.ndarray or None
        The unit of each fitted row of a ``fit_tvc`` model.

    Examples
    --------
    >>> from surpyval import DiscreteTimeCompetingRisks
    >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
    >>> e = ["wear", "cut", "wear", None, "cut", "wear", "cut", None,
    ...      "wear", None, "wear", "cut", "wear", "cut"]
    >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    >>> model = DiscreteTimeCompetingRisks.fit(x, z, e, baseline="constant")
    >>> model.beta.round(4)
    array([[0.2466],
           [2.2615]])
    >>> model.cif([2, 4], [1], "wear").round(4)
    array([0.3559, 0.5345])
    >>> model.cb(4, [1], "wear", method="lr").round(4)
    array([0.2402, 0.8057])
    """

    def __init__(
        self,
        link: str,
        baseline: str,
        causes: list,
        params: npt.ArrayLike,
        x: npt.NDArray,
        cause: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        names: list[str] | None,
        i: npt.NDArray | None = None,
    ) -> None:
        self.link = link
        self.baseline = baseline
        self.causes = list(causes)
        self.x = np.asarray(x, dtype=float)
        self._cause = np.asarray(cause, dtype=int)
        self.c = np.where(self._cause < 0, 1.0, 0.0)
        self.n = np.asarray(n, dtype=float)
        self.tl = np.asarray(tl, dtype=float)
        self.Z = np.asarray(Z, dtype=float).reshape(self.x.size, -1)
        self.is_tvc = i is not None
        self.tvc_subject_ids = i
        # The lives the bootstrap draws: each row's own, or (fit_tvc) all
        # the rows of a unit, which share its count n.
        self._life = np.arange(self.x.size)
        self._life_n = self.n
        if i is not None:
            _, first, self._life = np.unique(
                i, return_index=True, return_inverse=True
            )
            self._life_n = self.n[first]
        C, p = len(self.causes), self.Z.shape[1]
        self.columns = (
            list(names)
            if names is not None
            else [f"coef_{j}" for j in range(p)]
        )
        self.params = np.asarray(params, dtype=float)
        rows = (self.x, self._cause, self.n, self.tl, self.Z, C, baseline)
        # Where each cause's coefficients end depends on its baseline's
        # number, which the data give.
        none = [np.zeros(0, int) for _ in range(C)]
        q = Design(*rows, kept=none).q
        ends = np.cumsum([size + p for size in q])
        if self.params.size != ends[-1]:
            raise ValueError(
                f"params must hold each cause's baseline ({q} coefficients) "
                f"and one per column of Z ({ends[-1]} values), got "
                f"{self.params.size}."
            )
        self._starts = np.r_[0, ends[:-1]].astype(int)
        self.beta = np.array(
            [self.params[end - p : end] for end in ends]
        ).reshape(C, p)
        kept = [np.flatnonzero(~np.isnan(row)) for row in self.beta]
        self.aliased = np.flatnonzero(np.isnan(self.beta).any(axis=0))
        self._design = d = Design(*rows, kept=kept)
        self.parameter_names: list[str] = []
        #: The parameters that are a difference between two causes.
        self._contrast: set[int] = set()
        for j, own in enumerate(self.causes):
            for name in self._baseline_names(j):
                if name.startswith("- "):
                    self._contrast.add(len(self.parameter_names))
                    self.parameter_names.append(f"{own} {name}")
                else:
                    self.parameter_names.append(f"{own}: {name}")
            self.parameter_names += [f"{own}: {col}" for col in self.columns]
        self._place = np.flatnonzero(~np.isnan(self.params))
        self._T = d.T()
        self._bs = np.linalg.solve(self._T, self.params[self._place])
        self._curve = Fit(d, link, self._bs, "verified")
        if baseline == "free":
            self.alpha = _alphas(d, self.params[self._place])[:, 1:]
        self._log_likelihood = d.log_likelihood(self._bs, link)
        score, info = d.fisher(self._bs, link)
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov = np.full((d.size, d.size), np.nan)
        self._cov_s = cov
        self.maximum_gap = d.shortfall(link, self._bs)
        self.maximum = state(
            self.maximum_gap,
            score,
            cov,
            lambda: baseline == "log" and bool(d.separated().size),
        )

    def _baseline_names(self, j: int) -> list[str]:
        d = self._design
        if self.baseline != "free":
            return ["alpha", "gamma"][: d.q[j]]
        return [
            (
                f"- {self.causes[d.ref[k]]}: alpha_{k}"
                if d.certain[k]
                else f"alpha_{k}"
            )
            for k in d.periods[j]
        ]

    @property
    def e(self) -> npt.NDArray:
        """The cause of each fitted row, ``None`` for a censored one."""
        out = np.empty(self.x.size, dtype=object)
        for r, j in enumerate(self._cause):
            out[r] = self.causes[j] if j >= 0 else None
        return out

    # -- the parameters ---------------------------------------------------

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The covariance of :attr:`params`: the inverse of the Fisher
        information of the multinomial likelihood, over every cause's
        parameters at once (the terms between causes are not 0); ``nan``
        rows and columns for an aliased coefficient.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None],
        ...     baseline="constant", link="logit")
        >>> model.covariance().round(4)
        array([[0.4242, 0.0909],
               [0.0909, 1.0909]])
        """
        p = self.params.size
        out = np.full((p, p), np.nan)
        at = self._place
        out[np.ix_(at, at)] = self._T @ self._cov_s @ self._T.T
        return out

    def _k(self) -> int:
        return self._design.size

    # -- predictions ------------------------------------------------------

    def _number(self, event: Any) -> int:
        """The number of the cause ``event``."""
        for j, cause in enumerate(self.causes):
            if type(event) is not list and bool(event == cause):
                return j
        raise unknown_cause_error(event, self.causes)

    def _of_all(self, what: str, event: Any) -> None:
        """Refuse one cause's ``sf``, ``ff``, ``Hf`` or ``df``."""
        if event is not None:
            self._number(event)
            raise ValueError(
                f"{what} is of a failure of any cause and takes no event: "
                "what one cause alone would do with the others removed is "
                "not identified by these data. Use cif(x, Z, event) for the "
                "probability of failing from the cause by count x, "
                "iif(x, Z, event) for that of failing from it on count x, "
                "or hf(x, Z, event) for its hazard."
            )

    def _query(self, x: Any, Z: Any) -> tuple:
        """Counts and scaled covariate rows, paired, and a function giving
        a result the query's shape."""
        k, rows, shaped = self._query_rows(x, Z)
        return k, self._design.scaled(rows), shaped

    def _at(self, x: Any, Z: Any) -> tuple[npt.NDArray, npt.NDArray, Any]:
        k, zs, shaped = self._query(x, Z)
        with np.errstate(invalid="ignore"):
            k = np.where(np.isnan(k), np.nan, np.floor(k))
        H, F = self._curve.at_counts(k, zs)
        return H, F, shaped

    def cif(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        r"""The cumulative incidence: the probability of having failed
        from cause ``event`` by count ``x``, with the other causes at
        work, :math:`\sum_{k \le x} S(k - 1 \mid z)\, h_j(k \mid z)`.
        ``event=None`` gives that of any cause, ``1 - sf``, the sum of the
        causes'. Between whole counts it holds its value at the count
        below, and with a free baseline it holds after the last count with
        a unit at risk.

        Without covariates and with a free baseline it is the
        Aalen-Johansen estimate, ``CompetingRisks``'s.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> model.cif([1, 2, 3], event="a").round(4)
        array([0.1667, 0.3333, 0.5   ])
        >>> model.cif([1, 2, 3], event="b").round(4)
        array([0.    , 0.1667, 0.1667])
        """
        if event is None:
            return self.ff(x, Z)
        j = self._number(event)
        _, F, shaped = self._at(x, Z)
        if np.any(np.isposinf(np.asarray(x, dtype=float))):
            self._warn_open(F[:, j])
        return shaped(F[:, j])

    def _warn_open(self, F: npt.NDArray) -> None:
        """Say that an incidence at an infinite count was not found."""
        import warnings

        from surpyval.utils.warnings import caller_stacklevel

        if self.baseline == "log" and np.any(np.isnan(F)):
            warnings.warn(
                "The incidence at an infinite count is nan where units are "
                "still working after a million counts: the fitted hazard "
                "falls too fast for the sum over the counts to be finished. "
                "Ask at a finite count.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )

    def probability_of_cause(self, Z: Any, event: Any) -> Any:
        """The probability that a unit fails from ``event`` in the end,
        ``cif(inf, Z, event)``: one value per covariate row (a scalar for
        one row), summing to 1 over the causes. A free baseline says
        nothing past the last count with a unit at risk, so it is refused
        there: ``cif`` at that count is what the data give.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None],
        ...     baseline="constant")
        >>> model.probability_of_cause(None, "a").round(4)
        np.float64(0.75)
        """
        self._number(event)
        d = self._design
        if self.baseline == "free" and not d.certain[d.K]:
            raise ValueError(
                "The free baseline says nothing of what happens after count "
                f"{d.K}, the last with a unit at risk, so the probability "
                "of failing from a cause in the end is not estimated. Use "
                f"cif({d.K}, Z, event), the probability by that count, or "
                "fit baseline='constant' or 'log'."
            )
        return self.cif(np.inf, Z, event)

    def Hf(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The cumulative hazard of a failure of any cause, ``-log(sf)``.
        One cause's is refused (``event`` is taken only to say so)."""
        self._of_all("Hf", event)
        H, _, shaped = self._at(x, Z)
        return shaped(H)

    def sf(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The probability of surviving every cause past count ``x``. One
        cause's is refused: use :meth:`cif`.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> model.sf([1, 2, 3]).round(4)
        array([0.8333, 0.5   , 0.3333])
        """
        self._of_all("sf", event)
        H, _, shaped = self._at(x, Z)
        return shaped(np.exp(-H))

    def ff(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The probability of failing from any cause by count ``x``,
        ``1 - sf``, the sum of the causes' :meth:`cif`."""
        self._of_all("ff", event)
        H, _, shaped = self._at(x, Z)
        return shaped(-np.expm1(-H))

    def hf(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The hazard: the probability of failing on count ``x``, having
        survived the counts before, from cause ``event`` (its
        cause-specific hazard) or, with ``None``, from any cause, the sum
        of them. It is 0 off the whole counts.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> model.hf([1, 2, 3], event="a").round(4)
        array([0.1667, 0.2   , 0.3333])
        """
        j = None if event is None else self._number(event)
        k, zs, shaped = self._query(x, Z)
        p, each = self._curve.hazards(k, zs)
        return shaped(p if j is None else each[:, j])

    def _on_count(self, x: Any, Z: Any, j: int | None) -> Any:
        k, zs, shaped = self._query(x, Z)
        p, each = self._curve.hazards(k, zs)
        h = p if j is None else each[:, j]
        with np.errstate(invalid="ignore"):
            prev = np.where(np.isnan(k), np.nan, np.ceil(k) - 1.0)
        H, _ = self._curve.at_counts(prev, zs)
        with np.errstate(invalid="ignore"):
            out = np.where(h == 0, 0.0, h * np.exp(-H))
        return shaped(np.where(np.isnan(h), np.nan, out))

    def df(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The probability of failing on count ``x`` from any cause,
        ``hf`` times the survival to the count before (0 off the whole
        counts). That of one cause is :meth:`iif`."""
        self._of_all("df", event)
        return self._on_count(x, Z, None)

    def iif(self, x: Any, Z: Any = None, event: Any = None) -> Any:
        """The probability of failing on count ``x`` from cause
        ``event``: the step of its :meth:`cif` there."""
        validate_cif_event(event)
        return self._on_count(x, Z, self._number(event))

    # -- along a path of covariates ----------------------------------------

    def _on_path(self, x: Any, Z: Any, xl: Any, given: Any) -> tuple:
        """The whole counts of a query along a path of covariates, the
        counts its curves sum over, the covariates on each, and a function
        that gives a result the query's shape."""
        k, j, rows, shaped = self._along(x, Z, xl, given)
        if self.baseline != "free" and np.any(np.isposinf(k)):
            raise ValueError(
                "x has an infinite count, which is not worked out along a "
                "path of covariates. Ask at a finite count."
            )
        at = np.zeros(k.size, dtype=int)
        ok = ~np.isnan(k)
        if j.size:
            at[ok] = np.clip(k[ok] - (j[0] - 1.0), 0, j.size).astype(int)
        return k, at, j, rows, shaped

    def _path_values(
        self, fit: Fit, at: npt.NDArray, j: npt.NDArray, rows: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The cumulative hazard and the incidences after ``at`` steps of
        the path."""
        total, each = fit.curves(Path(j, fit.d.scaled(rows)))
        return (
            np.r_[0.0, total][at],
            np.vstack([np.zeros(fit.d.C), each])[at],
        )

    def cif_tvc(
        self,
        x: Any,
        Z: Any,
        event: Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> Any:
        """The probability that a unit whose covariates follow a path has
        failed from cause ``event`` by count ``x``.

        Parameters
        ----------
        x : array like
            The counts.
        Z : StepSchedule, CovariatePath or array like
            The path, as ``DiscreteTimeRegression``'s ``sf_tvc`` takes it:
            a covariate that changes at ``a`` acts from the next count. It
            must be known in advance, not driven by the unit's own state.
        event : object
            The cause.
        xl : array like, optional
            Where each stretch starts, only with an array ``Z``.
        given : float, optional
            Given survival of count ``given``: 0 at and before it, and
            after it the probability of failing from the cause since.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
        >>> e = ["wear", "cut", "wear", None, "cut", "wear", "cut", None,
        ...      "wear", None, "wear", "cut", "wear", "cut"]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     x, z, e, baseline="constant")
        >>> model.cif_tvc([2, 4], [[0], [1]], "wear", xl=[0, 2]).round(4)
        array([0.0464, 0.3362])
        """
        cause = self._number(event)
        k, at, j, rows, shaped = self._on_path(x, Z, xl, given)
        _, F = self._path_values(self._curve, at, j, rows)
        return shaped(np.where(np.isnan(k), np.nan, F[:, cause]))

    def sf_tvc(
        self,
        x: Any,
        Z: Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> Any:
        """The probability that a unit whose covariates follow a path
        survives every cause past count ``x`` (the arguments are
        :meth:`cif_tvc`'s; with ``given``, the survival from there)."""
        k, at, j, rows, shaped = self._on_path(x, Z, xl, given)
        H, _ = self._path_values(self._curve, at, j, rows)
        return shaped(np.where(np.isnan(k), np.nan, np.exp(-H)))

    @wald_needs_a_maximum
    def cb_tvc(
        self,
        x: Any,
        Z: Any,
        event: Any = None,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds along a path of covariates, on a cause's
        incidence (``on="cif"``) or on ``sf``, ``ff`` or ``Hf`` of all
        causes: the path as :meth:`cif_tvc` takes it, and the rest as
        :meth:`cb`. The hazard of a count depends on that count's
        covariates alone: bound it with :meth:`cb`.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
        >>> e = ["wear", "cut", "wear", None, "cut", "wear", "cut", None,
        ...      "wear", None, "wear", "cut", "wear", "cut"]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     x, z, e, baseline="constant")
        >>> model.cb_tvc(4, [[0], [1]], "wear", xl=[0, 2]).round(4)
        array([0.1604, 0.5733])
        """
        if _ON_ALIASES.get(on, on) == "hf":
            raise ValueError(
                "on='hf' is not bounded along a path: the hazard on a count "
                "depends on that count's covariates alone. Bound it with "
                "cb(k, z, event, on='hf'), z the covariates on count k."
            )
        check_alpha_ci(alpha_ci)
        asked = self._asked("cb_tvc", on, event, alpha_ci, bound, method)
        k, at, j, rows, shaped = self._on_path(x, Z, xl, given)
        zs = self._design.scaled(rows)

        def path(i: int) -> Path:
            return Path(j[: at[i]], zs[: at[i]])

        def values(
            fit: Fit, idx: npt.NDArray
        ) -> tuple[npt.NDArray, npt.NDArray]:
            H, F = self._path_values(fit, at[idx], j, rows)
            missing = np.isnan(k[idx])
            H[missing], F[missing] = np.nan, np.nan
            return H, F

        return shaped(
            self._bounded(k.size, path, values, *asked, n_boot, random_state)
        )

    # -- bounds -----------------------------------------------------------

    @wald_needs_a_maximum
    def cb(
        self,
        x: Any,
        Z: Any = None,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        r"""Confidence bounds at counts ``x`` and covariate rows ``Z`` on
        the cumulative incidence of cause ``event`` (``on="cif"``, the
        default), on its hazard (``on="hf"``; of any cause without an
        ``event``), or on ``sf``, ``ff`` or ``Hf`` of all causes.

        The incidence is bounded on the logit scale, the hazard on the
        link's, and ``sf``, ``ff`` and ``Hf`` on that of :math:`\log H`,
        so each stays in range.

        - ``method="wald"`` (the default): the delta method, with the
          exact gradient and the joint :meth:`covariance` of every
          cause's parameters.
        - ``method="lr"``: the likelihood-ratio bounds, the lowest and
          highest values at which the likelihood maximised with the
          quantity held, over every cause's parameters, is :math:`z^2 / 2`
          below its maximum. An incidence is not monotone in the
          parameters (a rise in another cause's hazard lowers it), so
          each side is also searched from other corners of the region; a
          side not confirmed warns.
        - ``method="bootstrap"``: the case bootstrap's percentile bounds,
          the units drawn with replacement and refitted ``n_boot`` times.
          A resample with no failure of some cause is kept with that
          cause's hazard at its limit, 0, and counted in one warning.
        - ``method="bca"``: the bias-corrected and accelerated interval
          (Efron 1987) of the same refits, the acceleration from the
          jackknife over the units.

        A value fixed by the data (an incidence of 0 before the cause's
        first failure under a free baseline) has itself as both bounds.

        Parameters
        ----------
        x : array like
            The counts.
        Z : array like or DataFrame, optional
            The covariate rows, paired with ``x`` as :meth:`cif` pairs
            them.
        event : object, optional
            The cause: needed for ``on="cif"``, optional for ``"hf"``, and
            refused for the others.
        on : str, optional
            ``"cif"``, ``"hf"``, ``"sf"`` (or ``"R"``), ``"ff"`` (or
            ``"F"``) or ``"Hf"``.
        alpha_ci : float, optional
            The bounds' total tail probability, 0.05 by default.
        bound : str, optional
            ``"two-sided"`` (a last axis ``[lower, upper]``), ``"lower"``
            or ``"upper"``.
        method : str, optional
            ``"wald"``, ``"lr"``, ``"bootstrap"`` or ``"bca"``.
        n_boot : int, optional
            Keyword only: the bootstrap's refits, 1000 by default.
        random_state : None, int or numpy.random.Generator, optional
            Keyword only: the bootstrap's seed; ``None`` draws from
            numpy's global generator.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> model.cb([1, 3], event="a").round(4)
        array([[0.0228, 0.6313],
               [0.1679, 0.8321]])
        >>> model.cb(3, event="a", method="lr").round(4)
        array([0.1562, 0.8438])
        """
        check_alpha_ci(alpha_ci)
        asked = self._asked("cb", on, event, alpha_ci, bound, method)
        on = _ON_ALIASES.get(on, on)
        k, rows, shaped = self._query_rows(x, Z)
        curve, zs = self._curve, self._design.scaled(rows)
        if on == "hf":
            whole = np.isfinite(k) & (k >= 1) & (k == np.floor(k))

            def one(i: int) -> Path:
                return Path(k[i : i + 1], zs[i : i + 1])

            def hazards(
                fit: Fit, idx: npt.NDArray
            ) -> tuple[npt.NDArray, npt.NDArray]:
                at, r = np.where(whole[idx], k[idx], 1.0), rows[idx]
                H, p, share = fit.outcomes(Path(at, fit.d.scaled(r)))
                F = p[:, None] * share
                off = ~whole[idx]
                H[off], F[off] = 0.0, 0.0
                bad = np.isnan(k[idx]) | ~np.all(np.isfinite(r), axis=1)
                H[bad], F[bad] = np.nan, np.nan
                return H, F

            return shaped(
                self._bounded(
                    k.size, one, hazards, *asked, n_boot, random_state
                )
            )
        if self.baseline == "log" and np.any(np.isposinf(k)):
            raise ValueError(
                "x has an infinite count, at which a log baseline's curves "
                "have no bound worked out. Ask at a finite count."
            )
        with np.errstate(invalid="ignore"):
            kk = np.where(np.isnan(k), np.nan, np.floor(k))
        return shaped(
            self._bounded(
                k.size,
                lambda i: curve.path(float(kk[i]), zs[i]),
                lambda fit, idx: fit.at_counts(
                    kk[idx], fit.d.scaled(rows[idx])
                ),
                *asked,
                n_boot,
                random_state,
            )
        )

    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: Any,
        Z: Any = None,
        event: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on :meth:`iif`, the probability of failing on
        count ``x`` from cause ``event``: the step of the incidence that
        :meth:`cb` bounds. They are on the logit scale, over every cause's
        parameters at once; the methods and the other arguments are those
        of :meth:`cb`. A probability of 0 fixed by the data, or off the
        whole counts, has itself as both bounds.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> model.iif([1, 3], event="a").round(4)
        array([0.1667, 0.1667])
        >>> model.iif_cb([1, 3], event="a").round(4)
        array([[0.0228, 0.6313],
               [0.0228, 0.6313]])
        """
        check_alpha_ci(alpha_ci)
        asked = self._asked("iif_cb", "iif", event, alpha_ci, bound, method)
        k, rows, shaped = self._query_rows(x, Z)
        zs = self._design.scaled(rows)
        whole = np.isfinite(k) & (k >= 1) & (k == np.floor(k))

        def path(i: int) -> Path:
            if self.baseline != "constant" or k[i] == 1:
                return self._curve.path(float(k[i]), zs[i])
            # (its counts before the one asked for are one stretch)
            both = np.broadcast_to(zs[i], (2, zs.shape[1]))
            return Path(np.ones(2), both, np.array([k[i] - 1.0, 1.0]))

        def steps(
            fit: Fit, idx: npt.NDArray
        ) -> tuple[npt.NDArray, npt.NDArray]:
            at = np.where(whole[idx], k[idx], 1.0)
            own = fit.d.scaled(rows[idx])
            before, _ = fit.at_counts(at - 1.0, own)
            _, each = fit.hazards(at, own)
            with np.errstate(invalid="ignore"):
                F = np.where(each == 0, 0.0, each * np.exp(-before)[:, None])
            F[~whole[idx]] = 0.0
            F[np.isnan(k[idx]) | ~np.all(np.isfinite(own), axis=1)] = np.nan
            return before, F

        return shaped(
            self._bounded(k.size, path, steps, *asked, n_boot, random_state)
        )

    def _asked(
        self,
        name: str,
        on: str,
        event: Any,
        alpha_ci: float,
        bound: str,
        method: str,
    ) -> tuple[_Target, float, str, str]:
        """What a bound is of, its level, side and method, checked (the
        level by the caller, whose own caller its warning is for)."""
        on = _ON_ALIASES.get(on, on)
        if on in ("df", "iif") and name != "iif_cb":
            raise ValueError(
                f"on={on!r} is not bounded by {name}: iif_cb(x, Z, event) "
                "bounds the chance of failing on a count from a cause, and "
                "on='hf' and on='cif' its hazard and its incidence."
            )
        if on not in (*_ON, "iif"):
            raise ValueError(
                f"on must be one of {_ON} (or 'R', 'F'), got {on!r}."
            )
        if bound not in BOUND_SIDES:
            raise ValueError(
                f"bound must be one of {BOUND_SIDES}, got {bound!r}."
            )
        method = check_bound_method(self, name, method, CB_METHODS)
        warn_past_tested(alpha_ci, method, depth=1)
        if on in ("cif", "iif"):
            validate_cif_event(event)
        elif on != "hf":
            self._of_all(on, event)
        cause = None if event is None else self._number(event)
        return _target(on, cause, self.link), alpha_ci, bound, method

    def _bounded(
        self,
        size: int,
        path: Callable[[int], Path],
        values: Callable[[Fit, npt.NDArray], tuple[npt.NDArray, npt.NDArray]],
        target: _Target,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> npt.NDArray:
        """The bounds on ``target`` at ``size`` points: ``path(i)`` the
        steps point ``i`` sums over, and ``values(fit, idx)`` the
        cumulative hazard and the incidences of any fit at the points
        ``idx``."""
        from scipy import stats

        asked = (alpha_ci, bound)
        if method == "lr":
            # A one-sided bound above one half is the other side's.
            alpha_ci, bound = signed_side(alpha_ci, bound)
        side = bound
        if target.falls and bound != "two-sided":
            side = {"lower": "upper", "upper": "lower"}[bound]
        est = target.psi(*values(self._curve, np.arange(size)))
        lo, hi = est.copy(), est.copy()
        slopes = np.zeros((size, self._design.size))
        for i in np.flatnonzero(np.isfinite(est)).tolist():
            slopes[i] = self._functional(path(i), target, hessian=False)(
                self._bs
            )[1]
        idx = np.flatnonzero(np.any(slopes != 0, axis=1))
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        if idx.size and method == "wald":
            g = slopes[idx]
            se = np.sqrt(np.einsum("ij,jk,ik->i", g, self._cov_s, g))
            z = float(stats.norm.ppf(1.0 - tail))
            lo[idx], hi[idx] = est[idx] - z * se, est[idx] + z * se
        elif idx.size and method == "lr":
            crit = critical_value(alpha_ci, bound)
            sure = np.ones((idx.size, 2), dtype=bool)
            sides = {"two-sided": [0, 1], "lower": [0], "upper": [1]}[side]
            ways = tuple((-1.0, 1.0)[s] for s in sides)
            if crit > 0:
                for r, i in enumerate(idx.tolist()):
                    (lo[i], hi[i]), sure[r] = self._profiled(
                        self._functional(path(i), target), path(i), crit, ways
                    )
            if not np.all(sure[:, sides]):
                with bound_as_asked(
                    asked[1], "Compare it with method='bootstrap'", asked[0]
                ):
                    warn_unsettled(
                        "on the cumulative incidence, the hazard or the "
                        "survival function",
                        found=["search"],
                    )
        elif idx.size:
            lo[idx], hi[idx] = self._boot_ends(
                lambda fit: target.psi(*values(fit, idx)),
                self._curve,
                tail,
                method,
                side,
                n_boot,
                random_state,
                on_curve=True,
            )
        with np.errstate(over="ignore"):
            lo, hi = target.back(lo), target.back(hi)
        return pick_side((hi, lo) if target.falls else (lo, hi), bound)

    def _functional(
        self, path: Path, target: _Target, hessian: bool = True
    ) -> Callable[[npt.NDArray], tuple[float, npt.NDArray, npt.NDArray]]:
        """``target`` over ``path`` on its scale, a function of the
        coefficients that gives its value, gradient and Hessian."""
        D = self._curve.blocks(path)

        def g(b: npt.NDArray) -> tuple[float, npt.NDArray, npt.NDArray]:
            with np.errstate(all="ignore"):
                v, G, Hess = self._curve.functional(
                    path, target.cause, b, D, hessian, target.step
                )
                psi, d1, d2 = target.scale(np.float64(v))
                return (
                    float(psi),
                    d1 * G,
                    d1 * Hess + d2 * np.outer(G, G),
                )

        return g

    def _profiled(
        self,
        g: Callable[[npt.NDArray], tuple[float, npt.NDArray, npt.NDArray]],
        path: Path | None,
        crit: float,
        sides: tuple[float, ...] = (-1.0, 1.0),
    ) -> tuple[tuple[float, float], tuple[bool, bool]]:
        """The likelihood-ratio ends of ``g`` on ``sides``
        (:func:`~surpyval.univariate.discrete_time_regression.
        profile_ends`), each side searched from the other corners of the
        region too (none for a linear ``g``, ``path`` None).

        The log-likelihood is concave, as those ends need: a row of it is
        linear in the causes' predictors plus ``G(u)``, ``u`` the log of
        the sum of their exponentials, which is convex, and ``G`` falls and
        is concave (``Design.observed`` has its slopes)."""
        d, link = self._design, self.link
        g = remembered(g)
        ends = [] if path is None else self._corners(path, crit)
        with np.errstate(all="ignore"):
            reach = np.array([g(b)[0] for b in ends])

            def corners(side: float) -> list[npt.NDArray]:
                if not ends:
                    return []
                far = np.where(np.isfinite(reach), side * reach, -np.inf)
                best = np.argsort(-far, kind="stable")[:CORNERS]
                return [ends[r] for r in best if np.isfinite(far[r])]

            return profile_ends(
                remembered(lambda b: d.log_likelihood(b, link)),
                lambda b: d.fisher(b, link),
                g,
                self._bs,
                self._cov_s,
                crit,
                corners,
                lambda b: d.observed(b, link),
                sides,
            )

    def _corners(self, path: Path, crit: float) -> list[npt.NDArray]:
        """Where one cause's linear predictor on one step of ``path`` is
        lowest or highest over the region, by its Wald approximation: the
        first, the middle and the last step with a hazard, for each
        cause."""
        D = self._curve.blocks(path)
        out = []
        for j in range(self._design.C):
            steps = np.flatnonzero(np.any(D[:, j] != 0, axis=1))
            if steps.size == 0:
                continue
            for r in np.unique(steps[[0, steps.size // 2, -1]]):
                move = self._cov_s @ D[r, j]
                size = np.sqrt(D[r, j] @ move)
                if np.isfinite(size) and size > 0:
                    move = np.sqrt(crit) * move / size
                    out += [self._bs - move, self._bs + move]
        return out if len(out) > 2 else []

    def _resampling(self, on_curve: bool = False) -> Any:
        """The case bootstrap's units (each life's ``n``, a unit of a
        ``fit_tvc`` drawn with all its rows) and its refit, which leaves
        out the coefficients its resample does not determine."""
        from surpyval._bootstrap import Resample, Resampling

        def refit(resample: Resample) -> Fit:
            counts = resample.counts.astype(float)[self._life]
            use = counts > 0
            design = Design(
                self.x[use],
                self._cause[use],
                counts[use],
                self.tl[use],
                self.Z[use],
                len(self.causes),
                self.baseline,
                within=self._design.kept,
            )
            bs, reached = design.maximise(self.link)
            return Fit(design, self.link, bs, reached)

        return Resampling(self._life_n, refit, multinomial=True)

    def _aliased_parameters(self) -> list[str]:
        """The names of the aliased coefficients (for ``param_cb``)."""
        return [
            self.parameter_names[r]
            for r in np.flatnonzero(np.isnan(self.params))
        ]

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str | int,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on one parameter, named as in
        :attr:`parameter_names` (or its index): ``"wald"``, ``"lr"`` (the
        profile likelihood's, over every cause's parameters),
        ``"bootstrap"`` or ``"bca"`` (the case bootstrap's percentile and
        BCa bounds, as :meth:`cb`'s). ``nan`` for an aliased coefficient.
        A resample with no failure of the cause leaves its coefficients at
        0 and its baseline at ``-inf``, and is counted in the warning.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
        >>> e = ["wear", "cut", "wear", None, "cut", "wear", "cut", None,
        ...      "wear", None, "wear", "cut", "wear", "cut"]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     x, z, e, baseline="constant")
        >>> model.param_cb("wear: coef_0", method="lr").round(4)
        array([0.4349, 5.2146])
        """
        r = self._parameter(name)
        check_alpha_ci(alpha_ci)
        if bound not in BOUND_SIDES:
            raise ValueError(
                f"bound must be one of {BOUND_SIDES}, got {bound!r}."
            )
        method = check_bound_method(self, "param_cb", method, CB_METHODS)
        warn_past_tested(alpha_ci, method)
        return self._param_bound(
            r,
            self.parameter_names[r],
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    def _param_bound(
        self,
        r: int,
        called: str,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> Any:
        """:meth:`param_cb` once its arguments are checked: the bounds on
        the ``r``-th parameter, which messages name as ``called`` (a
        multi-state model names the move)."""
        from scipy import stats

        if method == "lr":
            alpha_ci, bound = signed_side(alpha_ci, bound)
        if np.isnan(self.params[r]):
            return self._no_bound(called, bound, method, n_boot, random_state)
        if r in self._contrast and method in ("bootstrap", "bca"):
            raise ValueError(
                f"method={method!r} is not available for "
                f"{called!r}: it is a difference between "
                "two causes on a count where every unit at risk failed, "
                "which a resample without a failure of either there does not "
                "have. Use method='lr' or method='wald'."
            )
        a = self._T[int(np.flatnonzero(self._place == r)[0])]
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        lo = hi = float(self.params[r])
        if method == "wald":
            reach = float(
                stats.norm.ppf(1.0 - tail) * np.sqrt(a @ self._cov_s @ a)
            )
            lo, hi = lo - reach, hi + reach
        elif method == "lr":
            crit = critical_value(alpha_ci, bound)
            flat = np.zeros((a.size, a.size))
            sides = {"lower": [0], "upper": [1]}.get(bound, [0, 1])
            if crit > 0:
                (lo, hi), sure = self._profiled(
                    lambda b: (float(a @ b), a, flat),
                    None,
                    crit,
                    tuple((-1.0, 1.0)[s] for s in sides),
                )
                if not all(sure[s] for s in sides):
                    warn_unsettled(f"on {called!r}", found=["search"])
        else:
            j = int(np.searchsorted(self._starts, r, side="right")) - 1
            own = r - int(self._starts[j])
            ends = self._boot_ends(
                lambda fit: np.array([self._named(fit, j, own)]),
                self._curve,
                tail,
                method,
                bound,
                n_boot,
                random_state,
                limits=own < self._design.q[j]
                and not (self.baseline == "log" and own == 1),
            )
            lo, hi = float(ends[0][0]), float(ends[1][0])
        return pick_side((np.float64(lo), np.float64(hi)), bound)

    def _parameter(self, name: str | int) -> int:
        """The index of the parameter ``name``."""
        names = self.parameter_names
        if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
            if 0 <= int(name) < len(names):
                return int(name)
            raise ValueError(
                f"name must be one of {names} or an index below "
                f"{len(names)}, got {name!r}."
            )
        if name not in names:
            raise ValueError(f"name must be one of {names}, got {name!r}.")
        return names.index(name)

    def _no_bound(
        self,
        called: str,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> Any:
        """``param_cb``'s answer on an aliased coefficient: ``nan``, with
        the shared warning."""
        from surpyval._bootstrap import check_refits
        from surpyval.univariate.regression._aliasing import (
            not_estimated_bound,
        )

        if method in ("bootstrap", "bca"):
            # (what the method refuses on an estimated one)
            self._resampling()
            check_refits(n_boot, random_state)
        out = not_estimated_bound(called, bound)
        return out if bound == "two-sided" else out[0]

    def _named(self, fit: Fit, j: int, own: int) -> float:
        """The ``own``-th parameter of cause ``j`` in a refit: a
        coefficient it does not determine is 0, and the baseline of a
        cause with no failure ``-inf``."""
        d, q = fit.d, self._design.q[j]
        b = d.T() @ fit.bs
        if own >= q:
            at = np.flatnonzero(d.kept[j] == own - q)
            if at.size == 0:
                return 0.0
            return float(b[d.at[j].start + d.q[j] + at[0]])
        if self.baseline == "free":
            k = int(self._design.periods[j][own])
            return float(_alphas(d, b)[j, k]) if k <= d.K else -np.inf
        if d.q[j] == 0:
            return -np.inf if own == 0 else 0.0
        return float(b[d.at[j].start + own])

    # -- draws --------------------------------------------------------------

    def random(
        self, size: int, Z: Any = None, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Draw ``size`` lives, with their causes, for each covariate row
        of ``Z``. A free baseline says nothing past the last count with a
        unit at risk: a life that survives it has ``x = inf`` and cause
        ``None``.

        Returns the draws, a structured array with fields ``x`` (the
        count) and ``e`` (the cause), row by row, and the covariate row of
        each.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None],
        ...     baseline="constant")
        >>> draws, _ = model.random(4, random_state=1)
        >>> draws["x"], list(draws["e"])
        (array([ 3., 10.,  1., 10.]), ['a', 'a', 'b', 'a'])
        """
        from surpyval.utils.rng import as_generator

        if not (isinstance(size, (int, np.integer)) and size >= 0):
            raise ValueError(f"size must be a whole number, got {size!r}.")
        rng = as_generator(random_state)
        if Z is None and self.Z.shape[1] == 0:
            rows = np.zeros((1, 0))
        else:
            _, rows, _ = self._query_rows(1.0, Z)
        x, e = [], []
        for row in rows:
            u = rng.uniform(size=(2, int(size)))
            k = self._invert(-np.log1p(-u[0]), row)
            x.append(k)
            dies = np.isfinite(k)
            zs = np.repeat(self._design.scaled(row[None, :]), k.size, axis=0)
            at = np.where(dies, k, 1.0)
            _, _, share = self._curve.outcomes(Path(at, zs))
            past = u[1][:, None] >= np.cumsum(share, axis=1)
            # (a sum short of 1 by rounding: the last cause at work)
            last = share.shape[1] - 1 - np.argmax(share[:, ::-1] > 0, axis=1)
            cause = np.minimum(past.sum(axis=1), last)
            own = np.empty(k.size, dtype=object)
            for r in np.flatnonzero(dies):
                own[r] = self.causes[cause[r]]
            e.append(own)
        out = np.empty(
            rows.shape[0] * int(size), dtype=[("x", float), ("e", object)]
        )
        out["x"], out["e"] = np.concatenate(x), np.concatenate(e)
        return out, np.repeat(rows, int(size), axis=0)

    def _invert(self, target: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
        """The first count at which the cumulative hazard at ``row``
        reaches each target, ``inf`` for none."""
        zs = self._design.scaled(row)
        if not np.all(np.isfinite(zs)):
            return np.full(target.size, np.nan)
        if target.size == 0:
            return target
        if self.baseline == "constant":
            term = self._curve.outcomes(self._curve.path(1.0, zs))[0][0]
            with np.errstate(divide="ignore"):
                k = np.ceil(target / term * (1.0 - 1e-15))
            return np.maximum(k, 1.0)
        J = self._design.K if self.baseline == "free" else 64
        while True:
            H, _ = self._curve.curves(self._curve.path(float(J), zs))
            if self.baseline == "free" or H[-1] >= target.max() or J > 2**24:
                break
            J *= 2
        at = np.searchsorted(H, target, side="left")
        return np.where(at < J, at + 1.0, np.inf)

    # -- saving -------------------------------------------------------------

    def to_dict(self) -> dict:
        """A plain, JSON-ready dictionary of the model: its causes, link,
        baseline, parameters and the data it was fitted to (which the
        likelihood-ratio and bootstrap bounds refit).

        Examples
        --------
        >>> import surpyval
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [1, 2, 2, 3, 3, 4], None, ["a", "b", "a", "a", None, None])
        >>> back = surpyval.from_dict(model.to_dict())
        >>> back.cif(3, event="a").round(4)
        np.float64(0.5)
        """
        return declared_to_dict(self)

    _model_tag = "DiscreteTimeCompetingRisksModel"
    _model_kind = "a discrete-time competing-risks regression"
    _fields = (
        Field("link"),
        Field("baseline"),
        Field("causes", _LABELS),
        Field("params", FLOATS.numbers()),
        Field("parameter_names", LIST),
        Field("x", FLOATS.numbers()),
        Field("cause", INTS, attr="_cause"),
        Field("n", FLOATS.numbers()),
        Field("tl", FLOATS.numbers()),
        Field("Z", TOLIST),
        Field("columns", LIST),
        Field("feature_names", LIST, optional=True),
        Field("tvc_subject_ids", UNIT_IDS, optional=True),
    )

    @classmethod
    def _from_fields(
        cls, values: dict[str, Any]
    ) -> DiscreteTimeCompetingRisksModel:
        link, baseline = values.pop("link"), values.pop("baseline")
        check_link_and_baseline(link, baseline)
        # (the names are the model's own, made again from the columns)
        values.pop("parameter_names")
        x = values.pop("x")
        return cls(
            link,
            baseline,
            values.pop("causes"),
            values.pop("params"),
            x,
            values.pop("_cause"),
            values.pop("n"),
            values.pop("tl"),
            values.pop("Z").reshape(x.size, -1),
            values.pop("columns"),
            values.pop("tvc_subject_ids", None),
        )

    def __repr__(self) -> str:
        table = self.summary().round(6).to_string()
        d = self._design
        failed = ", ".join(
            f"{count:g} {cause}"
            for count, cause in zip(d.failures, self.causes)
        )
        return (
            "Discrete-Time Competing-Risks Regression\n"
            "========================================\n"
            f"Link       : {self.link}\n"
            f"Baseline   : {self.baseline}\n"
            f"Units      : {self._life_n.sum():g} (failed: {failed}; "
            f"{d.trials:g} unit-counts at risk)\n"
            f"Log-Like   : {self.log_likelihood:.6g}\n"
            f"{table}"
        )


def _alphas(d: Design, b: npt.NDArray) -> npt.NDArray:
    """A free baseline's values from the coefficients ``b`` (at covariates
    of 0), one row per cause and one column per count from 0."""
    out = np.full((d.C, d.K + 1), -np.inf)
    for j in range(d.C):
        own = d.periods[j]
        out[j, own] = b[d.at[j].start : d.at[j].start + own.size]
        out[j, d.certain & d.on[:, j]] = np.inf
    return out


# ---------------------------------------------------------------------------
# The fitter
# ---------------------------------------------------------------------------


def check_link_and_baseline(link: str, baseline: str) -> None:
    if link == "probit":
        raise ValueError(
            "link='probit' has no joint model of several causes: the "
            "hazards of the causes would have to add up to at most 1, "
            "which a probit for each does not hold them to. Use "
            "link='logit' (the baseline-category logit) or "
            "link='cloglog' (grouped proportional hazards)."
        )
    if link not in LINKS:
        raise ValueError(
            f"link must be one of {LINKS}, got {link!r}: cloglog is the "
            "grouped proportional hazards model (its coefficients log "
            "cause-specific hazard ratios), logit the baseline-category "
            "logit."
        )
    if baseline not in BASELINES:
        raise ValueError(
            f"baseline must be one of {BASELINES}, got {baseline!r}: "
            "'free' gives each cause its own hazard on each count, "
            "'constant' one hazard for every count, 'log' a hazard that "
            "moves as a power of the count."
        )


def _no_weights(fitter: Any, w: Any, method: str, name: str = "w") -> None:
    if w is not None:
        from surpyval.utils.weights import refuse_unsupported_weights

        raise refuse_unsupported_weights(fitter, method, name)


def _refuse_forms(x: Any, c: Any, tr: Any) -> None:
    """Refuse the censoring and truncation this likelihood has no term
    for, naming what takes them."""
    flags = np.zeros(1) if c is None else numeric_array(c, "c")
    if numeric_array(x, "x").ndim == 2 or np.any((flags == -1) | (flags == 2)):
        raise ValueError(
            "Left- and interval-censored counts (c = -1 or 2, or a "
            "two-column x) are not taken: their likelihood is not a "
            "product of trials, one per count. Fit "
            "surpyval.ParametricCompetingRisksRegression to the counts as "
            "intervals (a failure on count k as [k - 1, k]), or without "
            "covariates surpyval.CompetingRisks."
        )
    if tr is not None and np.any(np.isfinite(np.asarray(tr, dtype=float))):
        raise ValueError(
            "Right truncation (a finite tr) is not taken: the likelihood "
            "of a life seen only if it failed by tr divides by F(tr), which "
            "is not a product of trials, one per count. Fit the units seen "
            "whether or not they failed (their tr infinite). "
            + who_takes("tr", "causes-regression")
        )


def _refuses_changing_covariates(fit: Callable) -> Callable:
    """Refuse a ``SurpyvalData`` whose covariates change over time, which
    has no argument of ``fit`` to go in: it would be read as a data set of
    one cause."""

    @functools.wraps(fit)
    def wrapper(self: Any, x: Any = None, *args: Any, **kwargs: Any) -> Any:
        if getattr(x, "time_varying_covariates", None) is not None:
            raise ValueError(
                "The SurpyvalData x has covariates that change over time, "
                "which fit does not take. Give them to "
                "DiscreteTimeCompetingRisks.fit_tvc as start-stop rows: "
                "i, xl, xr, the cause e on the row that ends at each "
                "failure, and Z."
            )
        if x is None:
            return fit(self, *args, **kwargs)
        return fit(self, x, *args, **kwargs)

    return wrapper


def _fitted(
    x: npt.NDArray,
    e: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    link: str,
    baseline: str,
    names: list[str] | None,
    i: npt.NDArray | None = None,
) -> DiscreteTimeCompetingRisksModel:
    """The model fitted to checked rows, ``e`` ``None`` on a censored
    one."""
    if x.size == 0:
        raise ValueError("Every row has a count weight n of 0.")
    causes = ordered_labels(e)
    if not causes:
        raise NoFiniteMaximumError(
            "The discrete-time competing-risks regression has no finite "
            "maximum: no unit failed, so every hazard estimate is 0. Bound "
            "the hazard of any cause per count instead with the exact "
            "(Clopper-Pearson) upper bound, surpyval.Bernoulli.fit([0], "
            f"n=[{float(np.sum(n * (x - tl))):g}])"
            ".param_cb('p', bound='upper')."
        )
    cause = np.full(x.size, -1)
    for j, own in enumerate(causes):
        cause[label_mask(e, own)] = j
    d = Design(x, cause, n, tl, Z, len(causes), baseline)
    if d.k.size == 0 and Z.shape[1]:
        raise NoFiniteMaximumError(
            "On every count with a failure every unit at risk failed, from "
            "one cause, so the free baseline's hazard is 1 there whatever "
            "the covariates and the data say nothing of their effect. Fit "
            "surpyval.CompetingRisks without covariates, or use "
            "baseline='constant' or 'log'."
        )
    if baseline == "log" and d.K < 2:
        raise ValueError(
            "baseline='log' needs units at risk on more than one count to "
            "say how the hazard moves, and none was after count 1. Use "
            "baseline='constant'."
        )
    _warn_aliased(d, causes, Z.shape[1], names)
    bs, reached = d.maximise(link)
    if reached != "verified":
        moved = d.run_off()
        if moved is not None:
            raise NoFiniteMaximumError(_separated_by(moved, causes, names))
    if reached == "unverified":
        raise ValueError(
            "The discrete-time competing-risks regression did not converge "
            f"in {MAX_ITER} Fisher scoring steps, nor by Newton's "
            "method. Check the covariates for values far from the rest, "
            "or rescale them."
        )
    b = d.T() @ bs
    params = []
    for j in range(d.C):
        own = b[d.at[j]]
        beta = np.full(Z.shape[1], np.nan)
        beta[d.kept[j]] = own[d.q[j] :]
        params += [own[: d.q[j]], beta]
    model = DiscreteTimeCompetingRisksModel(
        link,
        baseline,
        causes,
        np.concatenate(params),
        x,
        cause,
        n,
        tl,
        Z,
        names,
        i,
    )
    warn_state(model.maximum, "The discrete-time competing-risks regression")
    return model


def _separated_by(
    moved: list[npt.NDArray], causes: list, names: list[str] | None
) -> str:
    """The refusal of data on which the coefficients of the columns
    ``moved`` of ``Z``, cause by cause, run off."""
    ran = []
    for cause, own in zip(causes, moved):
        called = [
            repr(names[col] if names else f"coef_{col}")
            for col in own[own >= 0].tolist()
        ]
        if np.any(own < 0):
            called.append("'gamma' (the slope of its log baseline)")
        if called:
            ran.append(f"{', '.join(called)} of cause {cause!r}")
    start = (
        "The discrete-time competing-risks regression has no finite maximum: "
    )
    if not ran:
        return (
            f"{start}every unit failed on its first count at risk, so the "
            "chance of surviving a count is estimated as 0. Use "
            "baseline='free'."
        )
    return (
        f"{start}the coefficient(s) {' and '.join(ran)} run to infinity, as "
        "the covariates (or a log baseline) separate those failures from the "
        "other outcomes on the counts they shared. Merge the covariate "
        "levels in which the cause has no failure with others, leave the "
        "separating covariate out, or merge the cause with another "
        "(surpyval.CompetingRisks gives the incidences without covariates)."
    )


def _warn_aliased(
    d: Design, causes: list, columns: int, names: list[str] | None
) -> None:
    """The one warning of the columns the data do not determine, naming
    the causes where it is not all of them."""
    import warnings

    from surpyval.utils.warnings import caller_stacklevel

    said = []
    for col in range(columns):
        out = [c for c, own in zip(causes, d.kept) if col not in own]
        if out:
            text = f"{col} ({names[col]!r})" if names else str(col)
            if len(out) < len(causes):
                text += " (for " + ", ".join(repr(c) for c in out) + ")"
            said.append(text)
    if said:
        warnings.warn(
            f"Covariate column(s) {', '.join(said)} of Z cannot be "
            "estimated: each is constant or a combination of the others "
            "over the units at risk where the cause's failures are. Their "
            "coefficients are aliased -- reported as nan, as R reports NA "
            "-- and the model is fitted on the other columns.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


@refuses_fit_bayes(
    "DiscreteTimeCompetingRisks",
    (
        "no Bayesian target is written for it: its baseline can have a "
        "parameter for every cause and count, a number that grows with the "
        "follow-up, which the Laplace engine has not been checked on"
    ),
    "Use ParametricCompetingRisksRegression.fit_bayes on the counts as "
    "times, where a life has many of them.",
)
class DiscreteTimeCompetingRisks_(ToldApart):
    r"""Discrete-time competing-risks regression: lives counted in whole
    units (landings, cycles, shots), each ending from one of several
    causes, with covariates on the hazard of each cause on each count. The
    link is ``"cloglog"`` (the default: grouped proportional hazards) or
    ``"logit"`` (the baseline-category logit), and each cause has a free
    (the default), constant or log-linear baseline of its own. Every
    cause's parameters are fitted together, by maximum likelihood; see
    :class:`DiscreteTimeCompetingRisksModel` for what the fitted model
    gives, and every bound (``"wald"``, ``"lr"``, ``"bootstrap"`` and
    ``"bca"``).

    With one cause it is :data:`surpyval.DiscreteTimeRegression`, and
    without covariates a free baseline gives the Aalen-Johansen incidences
    of :class:`surpyval.CompetingRisks`. A binomial regression per cause,
    the other causes' failures taken as survivals, is not this model.

    Examples
    --------
    >>> from surpyval import DiscreteTimeCompetingRisks
    >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
    >>> e = ["wear", "cut", "wear", None, "cut", "wear", "cut", None,
    ...      "wear", None, "wear", "cut", "wear", "cut"]
    >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    >>> model = DiscreteTimeCompetingRisks.fit(x, z, e, link="logit",
    ...                                        baseline="log")
    >>> model.cif(5, [[0], [1]], "wear").round(4)
    array([0.0595, 0.6159])
    """

    name = "DiscreteTimeCompetingRisks"

    def __repr__(self) -> str:
        return (
            "DiscreteTimeCompetingRisks: lives in whole counts with "
            "covariates on the hazard of each cause per count"
        )

    _data_kind = "causes-regression"
    #: ``w`` is an argument of the fits only to be refused
    _refuses_weights = True
    #: ``tr`` too, where it is finite
    _refuses_right_truncation = True

    @refuses_other_letters()
    @dataframe_covariates
    @_refuses_changing_covariates
    @accepts_surpyval_data
    @covariates_optional
    def fit(
        self,
        x: npt.ArrayLike,
        Z: Any,
        e: Any,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        tr: npt.ArrayLike | None = None,
        w: Any = None,
    ) -> DiscreteTimeCompetingRisksModel:
        """Fit every cause's hazard per count to lives counted in whole
        units.

        Parameters
        ----------
        x : array like
            Each life's count: the count it failed on, or the last count it
            survived. Whole numbers; a failure on count 1 or later. Or a
            :class:`~surpyval.SurpyvalData` holding the lives and their
            causes (and then the other data arguments are left out).
        Z : array like, DataFrame or None
            The covariates, one row per life (a 1-D array for one
            covariate), the same for every cause. A DataFrame's column
            names name the coefficients. None fits the baselines alone.
        e : array like
            The cause of each failure: any hashable labels; ``None`` (or
            ``NaN``) for a censored life.
        c : array like, optional
            0 for a failure and 1 for a right-censored life, taken from
            ``e`` if not given. A failure with no cause is refused.
        n : array like, optional
            The number of lives in each row, 1 by default.
        tl : array like, optional
            Delayed entry: the counts each life had already survived when
            it came under observation (0 by default).
        link : str, optional
            ``"cloglog"`` (the default) or ``"logit"``. ``"probit"`` has
            no joint model of several causes and is refused.
        baseline : str, optional
            ``"free"`` (the default: a value for each cause on each count
            it has a failure on; its hazard is 0 on the others),
            ``"constant"`` or ``"log"`` (``alpha + gamma log k``).
        tr : array like, optional
            Right truncation: refused unless infinite.
        w : array like, optional
            Weights: refused (not built); identical units are counts,
            ``n``.

        Returns
        -------
        DiscreteTimeCompetingRisksModel

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) When it is proven that the likelihood has no
            finite maximum (no failures, or covariates that separate a
            cause's failures from the other outcomes), naming the
            covariates, the causes and what to do.

        Notes
        -----
        A row with a missing covariate is left out, with one warning
        giving the count. A coefficient the data do not determine is
        aliased: ``nan`` in ``params``, with one warning; it can be so for
        one cause and not for another, as a cause tells nothing of a
        covariate that did not vary on the counts it has failures on.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit(
        ...     [3, 5, 2, 8, 4, 6, 1, 7], [1, 0, 1, 0, 1, 0, 1, 0],
        ...     ["a", "a", "b", None, "a", "b", "a", None],
        ...     baseline="constant")
        >>> model.parameter_names
        ['a: alpha', 'a: coef_0', 'b: alpha', 'b: coef_0']
        >>> model.params.round(4)
        array([-3.2183,  2.2589, -3.2183,  1.1603])
        """
        from surpyval.utils.data_formats import resolve_cr_censoring

        _no_weights(self, w, "fit")
        check_link_and_baseline(link, baseline)
        if e is None:
            raise ValueError(
                "e is needed: the cause of each failure, None for a "
                "censored life. For lives of one cause use "
                "surpyval.DiscreteTimeRegression."
            )
        _refuse_forms(x, c, tr)
        e_, flags = resolve_cr_censoring(e, c, x)
        x_, c_, n_, tl_ = as_count_rows(x, flags, n, tl, None)
        e_ = check_c_and_e(c_, e_)
        Zarr, names = count_covariates(Z, x_.size)
        names = names or fit_columns()
        keep = n_ > 0
        if Zarr.shape[1]:
            from surpyval.utils.covariates import finite_covariate_mask

            keep &= finite_covariate_mask(Zarr)
        return _fitted(
            x_[keep],
            e_[keep],
            n_[keep],
            tl_[keep],
            Zarr[keep],
            link,
            baseline,
            names,
        )

    @refuses_other_letters()
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        e_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        formula: str | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        tr_col: str | None = None,
        w_col: str | None = None,
    ) -> DiscreteTimeCompetingRisksModel:
        """Fit from a DataFrame (pandas, or a Polars or Arrow table): the
        count, cause (blank for a censored life), censoring, count weight
        and entry columns by name, and the covariates by ``Z_cols`` or a
        ``formula`` (neither for the baselines alone), as :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> df = pd.DataFrame({
        ...     "landings": [3, 5, 2, 8, 4, 6, 1, 7],
        ...     "cause": ["a", "a", "b", None, "a", "b", "a", None],
        ...     "heavy": [1, 0, 1, 0, 1, 0, 1, 0]})
        >>> model = DiscreteTimeCompetingRisks.fit_from_df(
        ...     df, "landings", "cause", Z_cols="heavy", baseline="constant")
        >>> model.parameter_names
        ['a: alpha', 'a: heavy', 'b: alpha', 'b: heavy']
        """
        from surpyval.univariate.regression.regression_data import FrameDesign
        from surpyval.utils.dataframe import (
            cause_column,
            check_columns,
            require_frame,
        )

        _no_weights(self, w_col, "fit_from_df", "w_col")
        df = require_frame(df)
        check_columns(
            df,
            x_col=x_col,
            e_col=e_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
        )
        frame = None
        if Z_cols is not None or formula is not None:
            frame = FrameDesign(df, Z_cols, formula)
        rows = df if frame is None else frame.rows

        def column(col: str | None) -> Any:
            return None if col is None else rows[col].values

        def fit() -> DiscreteTimeCompetingRisksModel:
            Z = None
            if frame is not None:
                import pandas as pd

                Z = pd.DataFrame(
                    np.asarray(frame.Z, dtype=float),
                    columns=frame.feature_names,
                )
            return self.fit(
                rows[x_col].values,
                Z,
                cause_column(rows, e_col),
                column(c_col),
                column(n_col),
                column(tl_col),
                link=link,
                baseline=baseline,
                tr=column(tr_col),
            )

        return fit() if frame is None else frame.fit(fit)

    @refuses_other_letters()
    @dataframe_covariates
    def fit_tvc(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        e: Any,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w: Any = None,
    ) -> DiscreteTimeCompetingRisksModel:
        """Fit covariates that change over the counts, in start-stop rows
        as ``DiscreteTimeRegression.fit_tvc`` takes them: row ``(xl, xr]``
        of unit ``i`` holds the covariates of its counts ``xl + 1, ...,
        xr``, so a covariate that changes at count 4 has its new value from
        count 5.

        Parameters
        ----------
        i : array like
            The unit of each row, in any order.
        xl, xr : array like
            The counts the row covers. A unit's rows must not overlap; a
            gap is a time it was not watched, and a first ``xl`` above 0 a
            late entry.
        e : array like
            The cause on the row that ends at the unit's failure (its
            last), ``None`` on every other.
        Z : array like or DataFrame
            The covariates on each row. A missing value is refused.
        c : array like, optional
            0 on the row that ends at the failure and 1 on every other,
            taken from ``e`` if not given.
        n : array like, optional
            The number of units that share the history, the same on each of
            a unit's rows; 1 by default.
        link, baseline, w
            As for :meth:`fit`.

        Returns
        -------
        DiscreteTimeCompetingRisksModel
            With ``is_tvc`` set. ``cif_tvc``, ``sf_tvc`` and ``cb_tvc``
            predict along a path of covariates. The bootstrap draws units
            with all their rows.

        Examples
        --------
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> model = DiscreteTimeCompetingRisks.fit_tvc(
        ...     i=[0, 0, 1, 2, 2, 3, 4, 5, 6], xl=[0, 2, 0, 0, 1, 0, 0, 0, 0],
        ...     xr=[2, 5, 3, 1, 4, 6, 2, 5, 3],
        ...     e=[None, "a", "b", None, "a", None, "b", None, "a"],
        ...     Z=[0, 1, 0, 0, 1, 0, 1, 1, 0], baseline="constant")
        >>> model.beta.round(4)
        array([[0.8939],
               [0.2007]])
        """
        from surpyval.utils.data_formats import resolve_cr_censoring

        _no_weights(self, w, "fit_tvc")
        check_link_and_baseline(link, baseline)
        if e is None:
            raise ValueError(
                "e is needed: the cause on the row that ends at each "
                "failure, None on the others."
            )
        e_, flags = resolve_cr_censoring(e, c, xr)
        if np.shape(flags) != np.shape(e_):
            raise ValueError(
                f"c must have one entry per row ({np.size(e_)}), got "
                f"{np.size(flags)}."
            )
        e_ = check_c_and_e(flags, e_)
        Zarr = numeric_array(Z, "Z")
        if Zarr.ndim == 1:
            Zarr = Zarr[:, None]
        if Zarr.ndim != 2 or Zarr.shape[0] != e_.size:
            raise ValueError(
                f"Z must have one row per row of the data ({e_.size}), got "
                f"shape {Zarr.shape}."
            )
        # (the rows are put in order with their number beside them)
        order = np.arange(e_.size, dtype=float)[:, None]
        x_, _, n_, tl_, both, ident = unit_rows(
            i, xl, xr, flags, np.column_stack([Zarr, order]), n
        )
        return _fitted(
            x_,
            e_[both[:, -1].astype(int)],
            n_,
            tl_,
            both[:, :-1],
            link,
            baseline,
            fit_columns(),
            ident,
        )

    def fit_tvc_from_df(
        self,
        df: Any,
        i_col: str,
        xl_col: str,
        xr_col: str,
        e_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w_col: str | None = None,
    ) -> DiscreteTimeCompetingRisksModel:
        """:meth:`fit_tvc` from a DataFrame of start-stop rows: the columns
        by name, and the covariates by ``Z_cols`` or a ``formula``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import DiscreteTimeCompetingRisks
        >>> df = pd.DataFrame({
        ...     "tyre": [0, 0, 1, 2, 2, 3, 4, 5, 6],
        ...     "start": [0, 2, 0, 0, 1, 0, 0, 0, 0],
        ...     "stop": [2, 5, 3, 1, 4, 6, 2, 5, 3],
        ...     "cause": [None, "a", "b", None, "a", None, "b", None, "a"],
        ...     "wet": [0, 1, 0, 0, 1, 0, 1, 1, 0]})
        >>> model = DiscreteTimeCompetingRisks.fit_tvc_from_df(
        ...     df, "tyre", "start", "stop", "cause", "wet",
        ...     baseline="constant")
        >>> model.parameter_names
        ['a: alpha', 'a: wet', 'b: alpha', 'b: wet']
        """
        from surpyval.univariate.regression.tvc_fit import fit_tvc_df
        from surpyval.utils.dataframe import check_columns, require_frame

        _no_weights(self, w_col, "fit_tvc_from_df", "w_col")
        df = require_frame(df)
        columns = {"i": i_col, "xl": xl_col, "xr": xr_col, "e": e_col}
        if c_col is not None:
            columns["c"] = c_col
        check_columns(
            df, **{f"{arg}_col": col for arg, col in columns.items()}
        )
        check_columns(df, n_col=n_col)
        return fit_tvc_df(
            self.fit_tvc,
            df,
            columns,
            Z_cols,
            formula,
            n_col,
            link=link,
            baseline=baseline,
        )


#: The discrete-time competing-risks regression fitter.
DiscreteTimeCompetingRisks = DiscreteTimeCompetingRisks_()
