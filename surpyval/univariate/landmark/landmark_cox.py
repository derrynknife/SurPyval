"""Landmark Cox models: a Cox model of the landmark data at one landmark,
or a supermodel over many, and the dynamic predictions they give."""

from __future__ import annotations

import copy as copy_module
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    check_n_boot,
    percentile_interval,
)
from surpyval.serialisation import (
    RAW,
    TOLIST,
    Codec,
    Field,
    SerialisableMixin,
    declared_to_dict,
    to_native,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.shapes import numeric_array
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import (
    MEANING,
    names_its_missing_bounds,
    refuses_other_letters,
)

from ._data import Lives, check_landmarks, stack

_BASELINES = ("stratified", "pooled")
_TIES = ("efron", "breslow")


def _poly_names(degree: int) -> list[str]:
    return ["u" if k == 1 else f"u^{k}" for k in range(1, degree + 1)]


def _survival_bounds(
    H: npt.NDArray, se: npt.NDArray, z: float, bound_type: str
) -> tuple[npt.NDArray, npt.NDArray]:
    """Bounds ``(H_lower, H_upper)`` on the cumulative hazard ``H`` with
    standard error ``se``: normal on ``log H`` (``"log-log"``), on ``log
    S`` (``"log"``, the upper survival bound at most 1) or on ``S``
    (``"plain"``, inside [0, 1]), as the Cox model's ``cb``; both are
    ``H`` where ``se`` is 0."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if bound_type == "log":
            lo = np.maximum(H - z * se, 0.0)
            hi = H + z * se
        elif bound_type == "log-log":
            ratio = np.where(H > 0, se / H, 0.0)
            lo = H * np.exp(-z * ratio)
            hi = H * np.exp(z * ratio)
        else:
            S = np.exp(-H)
            lo = -np.log(np.minimum(S + z * S * se, 1.0))
            hi = -np.log(np.maximum(S - z * S * se, 0.0))
        flat = se == 0
        return np.where(flat, H, lo), np.where(flat, H, hi)


def _refuse_unknown(unknown: dict, qualname: str, weights: str = "w") -> None:
    """Refuse weights (with the package's refusal) and unknown keywords."""
    from surpyval.utils.weights import refuse_unsupported_weights

    if weights in unknown:
        raise refuse_unsupported_weights(LandmarkCox, qualname, weights)
    if unknown:
        letters = [k for k in unknown if k in MEANING]
        raise TypeError(
            "{}() got unexpected keyword argument(s) {}.{}".format(
                qualname,
                sorted(unknown),
                (
                    " The data's letters go in life: SurpyvalData(x, c, "
                    f"{letters[0]}=...)."
                    if letters
                    else ""
                ),
            )
        )


def _warn_landmarks_without_events(s: npt.NDArray, st: dict) -> None:
    """Warn, once for the fit, of the landmarks in whose window no unit
    failed, when each landmark has a baseline of its own
    (``baseline="stratified"``): naming each landmark with its number of
    units, saying what its baseline reads and what to do."""
    from surpyval.utils.warnings import caller_stacklevel

    c = np.asarray(st["c"])
    n = np.asarray(st["n"], dtype=float)
    lm = np.asarray(st["lm"])
    empty = [
        f"{float(v):g} ({float(n[lm == k].sum()):g} units)"
        for k, v in enumerate(s)
        if not np.any((lm == k) & (c == 0) & (n > 0))
    ]
    if not empty:
        return
    warnings.warn(
        f"No events within the window of {len(empty)} of {len(s)} "
        f"landmarks: {', '.join(empty)}. With baseline='stratified' such "
        "a landmark's baseline survival is undefined: it reads 1, with "
        "bounds [1, 1], only because none of its units failed in its "
        "window. Use baseline='pooled', or drop the landmark from 'at'.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _saveable(life: Any) -> dict:
    return life.to_dict()


def _life_from_dict(model_dict: dict) -> Any:
    from surpyval.utils.surpyval_data import SurpyvalData

    return SurpyvalData.from_dict(model_dict)


def _natives(values: Any) -> list:
    return [to_native(v) for v in values]


def _warn_effects_not_estimated(names: list[str]) -> None:
    """One warning that the effects of the covariates ``names``, which
    the landmark fit aliased, have no confidence bound by any method and
    are answered with ``nan``, in the fit warning's words: a covariate
    the landmark data cannot determine repeats others, is constant, or
    does not vary at the landmarks (with the default stratified
    baseline, a covariate equal for every unit at each landmark). The
    one remedy that works in every case is to leave the covariate out
    (a pooled baseline does not: the covariate's effect is then
    confounded with the baseline's trend over the landmarks). Nothing
    for no names."""
    from surpyval.utils.warnings import caller_stacklevel

    if not names:
        return
    if len(names) == 1:
        text = (
            "The effect of the covariate {} was not estimated: the "
            "partial likelihood of the landmark data does not depend on "
            "it (a covariate that repeats others, is constant, or does "
            "not vary at the landmarks; see model.aliased), so it has no "
            "confidence bound by any method. nan is returned. Remove the "
            "covariate and refit to bound the other effects without this "
            "warning."
        )
    else:
        text = (
            "The effects of the covariates {} were not estimated: the "
            "partial likelihood of the landmark data does not depend on "
            "them (covariates that repeat others, are constant, or do not "
            "vary at the landmarks; see model.aliased), so they have no "
            "confidence bound by any method. nan is returned for each. "
            "Remove the covariates and refit to bound the other effects "
            "without this warning."
        )
    warnings.warn(
        text.format(", ".join(repr(name) for name in names)),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


@refuses_fit_bayes(
    "LandmarkCox",
    "it counts each unit once for every landmark it reaches, so what it "
    "maximises is not the likelihood of the data for a prior to multiply",
    "Use CoxPH.fit_bayes on the units still at risk at one landmark.",
)
@names_its_missing_bounds
class LandmarkCox(SerialisableMixin):
    r"""
    Landmark Cox models and the dynamic predictions they give
    (van Houwelingen, 2007; van Houwelingen and Putter, 2011).

    A dynamic prediction is the chance that a unit still event-free at
    time ``s`` has its event within the next ``w``, given what is known
    about it at ``s``: :math:`P(T \le s + w \mid T > s, Z(s))`. Landmarking
    answers it directly. At a landmark time ``s``, take the units still at
    risk, their covariates as known at ``s``, and their follow-up cut at
    ``s + w`` (:func:`~surpyval.landmark`), and fit a Cox model to
    them. Because only units still at risk at ``s`` are used, and only
    what was known about them at ``s``, the prediction never uses the
    future, so it has no immortal-time bias.

    With one landmark the model is that Cox model. With several, the
    landmark data sets are stacked and fitted together as a *supermodel*:
    the effect of each covariate may change smoothly with the landmark,

    .. math::

        h(t \mid Z(s), s) = h_0(t \mid s)
        \exp\big(\beta(s)' Z(s)\big), \qquad s \le t \le s + w,
        \qquad \beta(s) = \beta_0 + \beta_1 u + \dots + \beta_d u^d,

    with :math:`u = (s - s_1) / (s_L - s_1)` (0 at the first landmark, 1
    at the last), or any basis of ``s`` given as ``basis``. The baseline
    hazard is either a separate one at each landmark
    (``baseline="stratified"``) or one shared baseline
    :math:`h_0(t) \exp(\theta(s))` with :math:`\theta(s) = \theta_1 u +
    \dots + \theta_d u^d` (``baseline="pooled"``), which predicts at any
    ``s`` between the first and last landmark. A unit appears once for
    each landmark it is at risk at, so its rows are correlated; the
    standard errors are therefore the robust (sandwich) ones, clustered on
    the unit (R's ``coxph(... + cluster(id))``), and so are the bounds on
    the predictions.

    Fit with :meth:`fit` or :meth:`fit_from_df`.

    Attributes
    ----------
    params : numpy.ndarray
        The coefficients, named by ``parameter_names``: each covariate's
        effect at the first landmark (``"z"``), its change along the
        basis (``"z*u"``, ``"z*u^2"``, ...) and, for a pooled baseline,
        the baseline's terms (``"u"``, ``"u^2"``, ...).
    landmarks : numpy.ndarray
        The landmark times fitted.
    window : float
        The prediction window ``w``.
    baseline : str
        ``"stratified"`` or ``"pooled"``.
    feature_names : list of str
        The covariates' names.
    cox : SemiParametricRegressionModel
        The Cox model of the stacked data.
    """

    _optimises = "partial likelihood"

    def __init__(self) -> None:
        self.params: npt.NDArray = np.empty(0)
        self.parameter_names: list[str] = []
        self.landmarks: npt.NDArray = np.empty(0)
        self.window: float = np.nan
        self.baseline: str = "stratified"
        self.degree: int = 0
        self.varying: tuple[int, ...] = ()
        self.feature_names: list[str] = []
        self.tie_method: str = "efron"
        self.n_units: int = 0
        self.n_rows: int = 0
        self.cox: Any = None
        self._basis: Callable | None = None
        self._basis_names: list[str] = []
        self._kept: npt.NDArray = np.empty(0, dtype=int)
        self._lives: Any = None
        self._life: Any = None
        self._stack: dict = {}
        self._X: npt.NDArray = np.empty((0, 0))
        self._robust: npt.NDArray = np.empty((0, 0))

    # -- fitting --------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        life: Any,
        at: npt.ArrayLike | float,
        horizon: float,
        baseline: str = "stratified",
        degree: int | None = None,
        basis: Callable[[npt.NDArray], npt.ArrayLike] | None = None,
        varying: Any = None,
        tie_method: str = "efron",
        **unknown: Any,
    ) -> LandmarkCox:
        """
        Fit a landmark Cox model (one landmark) or supermodel (several) to
        the landmark data of ``life`` (see :func:`~surpyval.landmark`).

        Parameters
        ----------
        life : SurpyvalData
            The units' lifetimes: time ``x``, ``c`` (0 the event, 1 still
            running), counts ``n``, entry ``tl``, unit ids ``i``,
            covariates ``Z`` (rows of a unit for one that changes) and
            measurements ``m``; the covariates at each landmark are those
            known then (see :func:`~surpyval.landmark`).
        at : float or array_like
            The landmark times ``L``.
        horizon : float
            The prediction window ``w``; follow-up is cut at ``L + w``.
        baseline : {'stratified', 'pooled'}, optional
            A baseline hazard of its own at each landmark (the default),
            or one shared baseline moved by the basis terms in ``L``.
        degree : int, optional
            The degree of the polynomial in ``u`` for the covariate
            effects (and a pooled baseline's terms). Default 2, or one
            less than the number of landmarks if that is smaller (0 for a
            single landmark: a Cox model at that landmark).
        basis : callable, optional
            Instead of the polynomial, a function of the landmark times
            (a 1-D array) returning one column per basis term (a spline
            basis, for example); the constant is always added. A model
            with a basis of its own cannot be saved by :meth:`to_dict`.
        varying : list, optional
            The covariates (names, or positions in the landmark data's
            ``Z``) whose effect changes with the landmark. Default: every
            covariate. The others have one effect at every landmark.
        tie_method : {'efron', 'breslow'}, optional
            The Cox model's handling of tied times.

        Returns
        -------
        LandmarkCox

        Examples
        --------
        A fixed covariate ``z`` whose effect fades: the chance of the
        event within 2 time units of each landmark:

        >>> import numpy as np
        >>> from surpyval import LandmarkCox, SurpyvalData
        >>> rng = np.random.default_rng(1)
        >>> z = rng.binomial(1, 0.5, 400).astype(float)
        >>> t = rng.weibull(1.5, 400) * 4 * np.exp(-0.5 * z)
        >>> life = SurpyvalData(x=np.minimum(t, 6), c=(t > 6).astype(int),
        ...                     Z=z[:, None], covariate_names=["z"])
        >>> model = LandmarkCox.fit(life, at=[0, 1, 2], horizon=2,
        ...                         degree=1)
        >>> model.predict([0, 2], [[0], [1]]).round(3)
        array([[0.274, 0.517],
               [0.492, 0.675]])
        """
        _refuse_unknown(unknown, "LandmarkCox.fit")
        lives = Lives(life)
        return cls._fit(
            lives,
            life,
            at,
            horizon,
            baseline,
            degree,
            basis,
            varying,
            tie_method,
        )

    @classmethod
    @refuses_other_letters()
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        at: npt.ArrayLike | float,
        horizon: float,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        i_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        baseline: str = "stratified",
        degree: int | None = None,
        basis: Callable[[npt.NDArray], npt.ArrayLike] | None = None,
        varying: Any = None,
        tie_method: str = "efron",
        **unknown: Any,
    ) -> LandmarkCox:
        """
        Fit from a DataFrame of the units' rows: the columns of the time
        (``x_col``), censoring flag, count, entry, unit id and covariates,
        read by :meth:`SurpyvalData.from_dataframe
        <surpyval.SurpyvalData.from_dataframe>` (a covariate that changes
        as several rows of a unit, with ``i_col`` and ``tl_col``); the
        rest is as :meth:`fit`. Measurements need a ``SurpyvalData`` with
        ``m`` and :meth:`fit`.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        from surpyval.utils.surpyval_data import SurpyvalData

        _refuse_unknown(unknown, "LandmarkCox.fit_from_df", "w_col")
        life = SurpyvalData.from_dataframe(
            df,
            x_col=x_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            i_col=i_col,
            Z_cols=Z_cols,
        )
        return cls.fit(
            life,
            at,
            horizon,
            baseline=baseline,
            degree=degree,
            basis=basis,
            varying=varying,
            tie_method=tie_method,
        )

    @classmethod
    def _fit(
        cls,
        lives: Lives,
        life: Any,
        at: Any,
        horizon: Any,
        baseline: str,
        degree: int | None,
        basis: Callable | None,
        varying: Any,
        tie_method: str,
    ) -> LandmarkCox:
        from surpyval import CoxPH
        from surpyval.univariate.regression.proportional_hazards import (
            cox_ph,
            cox_separation,
        )

        strata_set_internally = cox_ph.strata_set_internally

        check_option("baseline", baseline, _BASELINES)
        check_option("tie_method", tie_method, _TIES)
        s, w = check_landmarks(at, horizon)
        p = lives.p
        if p == 0:
            raise ValueError(
                "A landmark Cox model needs covariates, and the data has "
                "none: for the survival from a landmark without them, use "
                "landmark_kaplan_meier."
            )
        if varying is None:
            vary = tuple(range(p))
        else:
            given = [varying] if isinstance(varying, str) else list(varying)
            missing = [
                v for v in given if isinstance(v, str) and v not in lives.names
            ]
            if missing:
                raise ValueError(
                    "'varying' names {} not among the covariates {}.".format(
                        missing, lives.names
                    )
                )
            vary = tuple(
                sorted(
                    {
                        lives.names.index(v) if isinstance(v, str) else int(v)
                        for v in given
                    }
                )
            )
            if any(v < 0 or v >= p for v in vary):
                raise ValueError(
                    "'varying' must list column positions of Z (0 to "
                    "{}); got {}.".format(p - 1, list(vary))
                )
        model = cls()
        model.landmarks = s
        model.window = w
        model.baseline = baseline
        model.varying = vary
        model.feature_names = list(lives.names)
        model.tie_method = tie_method
        model._basis = basis
        if basis is None:
            if degree is None:
                degree = min(2, s.size - 1)
            if int(degree) != degree or degree < 0:
                raise ValueError(
                    "'degree' must be a whole number, 0 or more; got "
                    "{!r}.".format(degree)
                )
            degree = int(degree)
            if degree > s.size - 1:
                raise ValueError(
                    "With {} landmark(s) the polynomial in s can have "
                    "degree at most {}; got degree={}. Add landmarks or "
                    "lower the degree.".format(s.size, s.size - 1, degree)
                )
            model.degree = degree
            model._basis_names = _poly_names(degree)
        else:
            if degree is not None:
                raise ValueError(
                    "Give 'degree' (a polynomial in s) or 'basis' (your "
                    "own), not both."
                )
            G = np.asarray(basis(s), dtype=float)
            G = G.reshape(s.size, -1) if G.size else np.empty((s.size, 0))
            if not np.isfinite(G).all():
                raise ValueError(
                    "'basis' returned non-finite values at the landmarks."
                )
            model.degree = G.shape[1]
            model._basis_names = [f"g{k}" for k in range(1, G.shape[1] + 1)]
        st = stack(lives, s, w)
        empty = [
            float(v) for k, v in enumerate(s) if not (st["lm"] == k).any()
        ]
        if empty:
            raise ValueError(
                "No unit is still at risk at the landmark(s) {}: drop "
                "them from 'at'.".format(empty)
            )
        if not (st["c"] == 0).any():
            raise ValueError(
                "No event happens within the window of any landmark, so "
                "there is nothing to fit: lengthen 'horizon' or choose "
                "earlier landmarks."
            )
        X = model._design(st["Z"], st["L"])
        model.parameter_names = model._design_names()
        strata = st["lm"] if baseline == "stratified" else None
        if strata is not None:
            _warn_landmarks_without_events(s, st)
        fit_args = dict(
            x=st["x"],
            c=st["c"],
            n=st["n"],
            tl=st["L"],
            tie_method=tie_method,
            strata=strata,
        )
        refused_as = cox_separation.refused_as(
            f"{cox_separation.LEAVE_OUT}. To compare groups without a "
            "coefficient, use landmark_kaplan_meier on each.",
            model.parameter_names,
            event="every failure within the window",
            among="the units at risk"
            + ("" if strata is None else " from the same landmark"),
        )
        with (
            ignoring_warnings(message=".*cannot be estimated"),
            strata_set_internally(),
            refused_as,
        ):
            # Aliased columns are said in the covariates' terms below; a
            # landmark without events was said above, in its terms
            cox = CoxPH.fit(Z=X, **fit_args)
        kept = np.flatnonzero(~np.isnan(np.asarray(cox.params, float)))
        if kept.size < X.shape[1]:
            # The robust variances need the residuals of the fit without
            # the aliased columns.
            model._warn_aliased(np.setdiff1d(np.arange(X.shape[1]), kept))
            if kept.size == 0:
                raise ValueError(
                    "None of the coefficients can be estimated: the "
                    "covariates do not vary within the risk sets."
                )
            with ignoring_warnings(), strata_set_internally():
                cox = CoxPH.fit(Z=X[:, kept], **fit_args)
        model.cox = cox
        model._kept = kept
        params = np.full(X.shape[1], np.nan)
        params[kept] = np.asarray(cox.params, dtype=float)
        model.params = params
        model._lives = lives
        model._life = life
        model._stack = st
        model._X = X
        model.n_units = int(np.unique(st["unit"]).size)
        model.n_rows = int(st["unit"].size)
        model._robust = model._robust_covariance()
        return model

    def _warn_aliased(self, columns: npt.NDArray) -> None:
        """Say which coefficients the data cannot determine: whole
        covariates (columns of ``Z``) and single terms."""
        from surpyval.utils.warnings import caller_stacklevel

        p = len(self.feature_names)
        whole = [
            j
            for j in range(p)
            if np.isin([j] + self._columns_of(j), columns).all()
        ]
        covered = set(whole) | {c for j in whole for c in self._columns_of(j)}
        terms = [self.parameter_names[c] for c in columns if c not in covered]
        parts = []
        if whole:
            parts.append(
                "Covariate column(s) {} of Z cannot be estimated".format(
                    ", ".join(str(j) for j in whole)
                )
            )
        if terms:
            parts.append(
                "{} the term(s) {} cannot be estimated".format(
                    "and" if whole else "In the landmark model,", terms
                )
            )
        warnings.warn(
            " ".join(parts) + ": the partial likelihood of the landmark "
            "data does not depend on them (a covariate that repeats "
            "others, is constant, or does not vary at the landmarks). "
            "Their coefficients are aliased -- reported as nan -- and the "
            "model is fitted without them; predictions take them as 0. "
            "Remove the covariate, or lower 'degree' or set 'varying', to "
            "fit without this warning.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    # -- the design -----------------------------------------------------------

    def _terms(self, s: npt.NDArray) -> npt.NDArray:
        """The basis terms at landmark times ``s``, one column each."""
        s = np.asarray(s, dtype=float)
        if self._basis is not None:
            G = np.asarray(self._basis(s), dtype=float)
            return G.reshape(s.size, -1) if G.size else np.empty((s.size, 0))
        span = self.landmarks[-1] - self.landmarks[0]
        u = (s - self.landmarks[0]) / span if span > 0 else np.zeros(s.size)
        G = np.empty((s.size, self.degree))
        for k in range(self.degree):
            G[:, k] = u ** (k + 1)
        return G

    def _design(self, Z: npt.NDArray, s: npt.NDArray) -> npt.NDArray:
        """The Cox model's columns for covariates ``Z`` (one row each)
        known at landmarks ``s``."""
        G = self._terms(s)
        cols = [Z]
        for j in self.varying:
            cols.append(Z[:, [j]] * G)
        if self.baseline == "pooled":
            cols.append(G)
        return np.column_stack(cols).astype(float)

    def _design_names(self) -> list[str]:
        names = list(self.feature_names)
        for j in self.varying:
            names += [
                f"{self.feature_names[j]}*{g}" for g in self._basis_names
            ]
        if self.baseline == "pooled":
            names += list(self._basis_names)
        return names

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` none of whose coefficients the data can
        determine (``nan`` in ``params``)."""
        nan = np.isnan(self.params)
        p = len(self.feature_names)
        out = []
        for j in range(p):
            cols = [j] + self._columns_of(j)
            if nan[cols].all():
                out.append(j)
        return np.array(out, dtype=int)

    @property
    def maximum(self) -> str:
        """What the fit reached: ``"verified"`` for a maximum of the partial
        likelihood of the stacked data, ``"no finite maximum"`` where a
        coefficient runs off to infinity (``nan`` for its standard error),
        ``"unverified"`` where the search did not settle it; that of
        ``model.cox``, the Cox fit of the stacked data."""
        return str(self.cox.maximum)

    def _columns_of(self, j: int) -> list[int]:
        """The design columns of covariate ``j``'s change with ``s``."""
        if j not in self.varying:
            return []
        k = self.varying.index(j)
        start = len(self.feature_names) + k * self.degree
        return list(range(start, start + self.degree))

    # -- the coefficients -----------------------------------------------------

    def _influence_beta(self) -> npt.NDArray:
        """Each stacked row's dfbeta (its influence on the estimated
        coefficients), in the stacked order, over the estimated
        columns."""
        cache = self.__dict__.get("_dfbeta")
        if cache is None:
            cache = np.asarray(self.cox.compute_residuals("dfbeta"), float)
            cache = cache.reshape(self.n_rows, -1)
            self._dfbeta = cache
        return cache

    def _cluster(self, values: npt.NDArray) -> npt.NDArray:
        """Rows' influences summed by unit and scaled for the counts: the
        robust variance is ``sum over units of n_u (U_u / n_u)^2``, a unit
        of count ``n_u`` being that many independent units."""
        st = self._stack
        codes = st["unit"]
        size = len(self._lives.ids)
        out = np.zeros((size,) + values.shape[1:])
        np.add.at(out, codes, values)
        weight = self._lives.n
        return out / np.sqrt(weight).reshape((-1,) + (1,) * (out.ndim - 1))

    def _robust_covariance(self) -> npt.NDArray:
        D = self._cluster(self._influence_beta())
        k = self._kept
        p = self.params.size
        out = np.full((p, p), np.nan)
        out[np.ix_(k, k)] = D.T @ D
        # A coefficient that runs off to infinity has no standard error, as
        # in the Cox fit of the stacked data: its influences are those of
        # where the search stopped
        off = k[np.isnan(np.asarray(self.cox.standard_errors(), dtype=float))]
        out[off], out[:, off] = np.nan, np.nan
        return out

    @says_its_state
    def covariance(self, robust: bool = True) -> npt.NDArray:
        """
        The coefficients' covariance: the robust one, clustered on the
        unit (the default), or, with ``robust=False``, the model-based
        one, which treats a unit's rows at different landmarks as
        independent and is too small for a supermodel.
        """
        if robust:
            return self._robust.copy()
        p = self.params.size
        out = np.full((p, p), np.nan)
        k = self._kept
        out[np.ix_(k, k)] = np.asarray(self.cox.covariance(), dtype=float)
        return out

    @says_its_state
    def standard_errors(self, robust: bool = True) -> npt.NDArray:
        """The coefficients' standard errors (robust by default; see
        :meth:`covariance`)."""
        return np.sqrt(np.diag(self.covariance(robust)))

    def summary(self, alpha_ci: float = 0.05, robust: bool = True) -> Any:
        """
        The coefficients' table: estimate, standard error (robust,
        clustered on the unit, by default), z, p-value and the Wald
        bounds of the coefficient and of the hazard ratio ``exp(coef)``,
        with the columns of every regression model's ``summary``.
        """
        from surpyval.univariate.regression._summary import (
            coefficient_table,
        )

        check_alpha_ci(alpha_ci)
        return coefficient_table(
            list(self.parameter_names),
            self.params,
            self.standard_errors(robust),
            alpha_ci,
        )

    def _check_effect_s(self, s: npt.NDArray) -> None:
        lo, hi = self.landmarks[0], self.landmarks[-1]
        bad = (s < lo) | (s > hi)
        if bad.any():
            raise ValueError(
                "The landmark effects are fitted from s = {:g} to {:g}; "
                "got s = {}. Refit with landmarks covering it.".format(
                    lo, hi, s[bad].tolist()
                )
            )

    def beta(self, s: npt.ArrayLike) -> npt.NDArray:
        """
        Each covariate's effect (log hazard ratio) at landmark(s) ``s``:
        ``beta(s)``, shape ``np.shape(s) + (p,)``.
        """
        s_arr = np.asarray(s, dtype=float)
        flat = np.atleast_1d(s_arr).ravel()
        self._check_effect_s(flat)
        L = self._effect_matrix(flat)
        b = np.where(np.isnan(self.params), 0.0, self.params)
        out = np.einsum("mpk,k->mp", L, b)
        out[:, self.aliased] = np.nan
        return out.reshape(s_arr.shape + (len(self.feature_names),))

    @wald_needs_a_maximum
    def beta_cb(
        self,
        s: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on :meth:`beta`, each covariate's effect at the
        landmark(s) ``s``: shape ``np.shape(s) + (p, 2)`` two-sided,
        ``np.shape(s) + (p,)`` one-sided (``bound='lower'`` or
        ``'upper'``).

        ``method='wald'`` (the default) is ``b(s) +/- z se``, the standard
        error the robust one, clustered on the unit (see
        :meth:`covariance`).

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron 1981; Davison and Hinkley 1997, sections 3.5 and 5.2; van
        Houwelingen 2007, section 3, for the landmark data), the units
        (each with every landmark row it has) drawn and the landmark model
        refitted as for :meth:`cb`'s (``n_boot`` resamples, 1000 if left
        out, seeded by ``random_state``): the bounds are the ``alpha_ci /
        2`` and ``1 - alpha_ci / 2`` levels of the refits' ``b(s)``, each
        the ``(n_boot + 1) p``-th smallest. A refit that could not
        estimate a coefficient an effect uses has no value of that effect
        (counted in one warning), and is left out of its interval; a
        resample that ``fit`` refuses is left out and counted in one
        warning.

        A likelihood-ratio bound is refused: the stacked rows have no
        likelihood of their own (a pseudo-likelihood) to profile.

        Parameters
        ----------
        s : array like or scalar
            The landmark times, within the landmarks fitted.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : ('wald', 'bootstrap'), optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out); refused with the Wald bound.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``;
            refused with the Wald bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LandmarkCox, SurpyvalData
        >>> rng = np.random.default_rng(1)
        >>> z = rng.binomial(1, 0.5, 150).astype(float)
        >>> t = rng.weibull(1.5, 150) * 4 * np.exp(-0.5 * z)
        >>> life = SurpyvalData(
        ...     x=np.minimum(t, 6), c=(t > 6).astype(int), Z=z[:, None]
        ... )
        >>> model = LandmarkCox.fit(life, at=[0, 1, 2], horizon=2, degree=1)
        >>> model.beta_cb(1.0).round(4)
        array([[0.4685, 1.2517]])
        >>> model.beta_cb(
        ...     1.0, method="bootstrap", n_boot=50, random_state=1
        ... ).shape
        (1, 2)
        """
        method = check_bound_method(
            self,
            "beta_cb",
            method,
            ("wald", "bootstrap"),
            lr="the stacked rows have no likelihood of their own to profile "
            "(a unit appears at several landmarks: a pseudo-likelihood)",
        )
        if method != "bootstrap":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, ("two-sided", "lower", "upper"))
        s_arr = np.asarray(s, dtype=float)
        flat = np.atleast_1d(s_arr).ravel()
        b = self.beta(flat)
        L = self._effect_matrix(flat)
        shape = s_arr.shape + (b.shape[1],)
        if method == "bootstrap":
            out = self._bootstrap_beta_cb(
                b, L, flat, alpha_ci, bound, n_boot, random_state
            )
            out = out.reshape(shape + out.shape[2:])
        else:
            V = np.where(np.isnan(self._robust), 0.0, self._robust)
            se = np.sqrt(np.einsum("mpk,kl,mpl->mp", L, V, L))
            se[:, self.aliased] = np.nan
            if bound == "two-sided":
                z = norm.isf(alpha_ci / 2)
                out = np.stack([b - z * se, b + z * se], axis=-1)
                out = out.reshape(shape + (2,))
            else:
                z = norm.isf(alpha_ci)
                out = b - z * se if bound == "lower" else b + z * se
                out = out.reshape(shape)
        # An aliased covariate's effect (nan in beta) has no bound by any
        # method: its entries are nan, with one warning naming it.
        _warn_effects_not_estimated(
            [self.feature_names[j] for j in self.aliased]
        )
        return out

    def _bootstrap_beta_cb(
        self,
        b: npt.NDArray,
        L: npt.NDArray,
        s: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``beta_cb(method='bootstrap')`` at the landmarks ``s`` (see
        :meth:`beta_cb`): ``b`` the estimate, ``(len(s), p)``, and ``L``
        the effects' weights (:meth:`_effect_matrix`)."""
        from surpyval.univariate.regression.proportional_hazards._cox_bootstrap import (  # noqa: E501
            warn_unestimated,
        )

        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        uses = L != 0
        # (a coefficient the model itself does not estimate it takes as
        # 0, as each refit's does: not missing)
        known = np.isnan(self.params)
        counts = np.zeros(self.params.size, dtype=int)

        def effect(fit: LandmarkCox) -> npt.NDArray:
            params = np.full(self.params.size, np.nan)
            params[fit._kept] = np.asarray(fit.cox.params, dtype=float)
            off = np.isnan(params) & ~known
            counts[off] += 1
            out = np.einsum("mpk,k->mp", L, np.where(off | known, 0.0, params))
            return np.where(np.any(uses[..., off], axis=-1), np.nan, out)

        fits = bootstrap_draws(
            self._resampling(), effect, n_boot, random_state
        )
        fits.warn(
            likelihood=False,
            advice="the resamples that fail are left out; if many are, use "
            "method='wald'",
        )
        draws = fits.values.reshape(-1, b.size)
        warn_unestimated(counts, draws.shape[0], list(self.parameter_names))
        names = [f"{n} at s = {v:g}" for v in s for n in self.feature_names]
        out = percentile_interval(
            draws,
            alpha_ci,
            bound,
            b.ravel(),
            nan_skip=True,
            instead="method='wald'",
            alternative="method='wald'",
            names=names,
        )
        out = out.reshape(b.shape + out.shape[1:])
        nan = np.isnan(b)
        if bound == "two-sided":
            nan = nan[..., None]
        return np.where(nan, np.nan, out)

    def _effect_matrix(self, s: npt.NDArray) -> npt.NDArray:
        """``L[m, j, k]``: the weight of coefficient ``k`` in covariate
        ``j``'s effect at ``s[m]``."""
        p = len(self.feature_names)
        G = self._terms(s)
        L = np.zeros((s.size, p, self.params.size))
        for j in range(p):
            L[:, j, j] = 1.0
            cols = self._columns_of(j)
            if cols:
                L[:, j, cols] = G
        return L

    # -- predictions ----------------------------------------------------------

    def _check_s(self, s: Any) -> tuple[float, Any]:
        """The landmark ``s`` of a prediction and its stratum."""
        try:
            s = float(s)
        except (TypeError, ValueError):
            raise ValueError(
                "'s' (the landmark of the prediction) must be one time; "
                "got {!r}.".format(s)
            ) from None
        if self.baseline == "stratified":
            hit = np.flatnonzero(self.landmarks == s)
            if hit.size == 0:
                raise ValueError(
                    "A stratified supermodel has a baseline only at its "
                    "landmarks {}; got s = {:g}. Predict at one of them, "
                    "or fit with baseline='pooled', which predicts at any "
                    "s from the first landmark to the last.".format(
                        self.landmarks.tolist(), s
                    )
                )
            return s, int(hit[0])
        lo, hi = self.landmarks[0], self.landmarks[-1]
        if not lo <= s <= hi:
            raise ValueError(
                "The supermodel is fitted from s = {:g} to {:g}; got s = "
                "{:g}. Predict within that range, or refit with landmarks "
                "covering it.".format(lo, hi, s)
            )
        return s, None

    def _n_rows(self, Z: Any) -> int:
        """The number of covariate rows in a query's ``Z``."""
        import pandas as pd

        if isinstance(Z, pd.DataFrame):
            return len(Z)
        arr = np.asarray(Z, dtype=float)
        return 1 if arr.ndim <= 1 else arr.shape[0]

    def _rows(self, Z: Any, size: int) -> npt.NDArray:
        """The covariate rows of a query: one (for every time) or one per
        time."""
        import pandas as pd

        if isinstance(Z, pd.DataFrame):
            Z = Z[self.feature_names].to_numpy(dtype=float)
        Z = np.asarray(Z, dtype=float)
        p = len(self.feature_names)
        if Z.ndim <= 1:
            if Z.size != p:
                raise ValueError(
                    "Z must have {} covariate value(s) per row; got "
                    "{}.".format(p, Z.size)
                )
            return np.broadcast_to(Z.reshape(1, p), (size, p))
        if Z.shape[1] != p:
            raise ValueError(f"Z must have {p} column(s); got {Z.shape[1]}.")
        if Z.shape[0] == 1:
            return np.broadcast_to(Z, (size, p))
        if Z.shape[0] != size:
            raise ValueError(
                "Z has {} rows for {} times: give one row for every time, "
                "or one row per time.".format(Z.shape[0], size)
            )
        return Z

    def _Hf(
        self, x: Any, Z: Any, s: Any
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, tuple, Any, float]:
        """The cumulative hazard from ``s`` to each ``x``, flattened, with
        the design rows, the clipped times, the query's shape, the
        stratum and ``s``."""
        s, stratum = self._check_s(s)
        x_arr = numeric_array(x, "x")
        shape = x_arr.shape
        t = x_arr.ravel()
        if t.size == 0:
            return np.empty(0), np.empty((0, 1)), t, shape, stratum, s
        k = self._n_rows(Z)
        if t.size == 1 and k > 1:  # one time, several rows
            shape = (k,)
            t = np.repeat(t, k)
        Zr = self._rows(Z, t.size)
        X = self._design(Zr, np.full(Zr.shape[0], s))[:, self._kept]
        horizon = s + self.window
        past = t > horizon * (1 + 1e-12)
        if past.any():
            from surpyval.utils.warnings import caller_stacklevel

            warnings.warn(
                "{} of the times asked for are past the horizon s + w = "
                "{:g} the model was fitted to; their predictions are "
                "nan. Fit with a longer 'window' to predict further "
                "ahead.".format(int(past.sum()), horizon),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        tc = np.clip(np.where(np.isnan(t), s, t), s, horizon)
        if stratum is None:
            H = self.cox.Hf(tc, X) - self.cox.Hf(np.full(tc.size, s), X)
        else:
            H = self.cox.Hf(tc, X, stratum) - self.cox.Hf(
                np.full(tc.size, s), X, stratum
            )
        H = np.asarray(H, dtype=float).copy()
        H[past | np.isnan(t) | np.isnan(Zr).any(axis=1)] = np.nan
        return H, X, tc, shape, stratum, s

    def Hf(self, x: npt.ArrayLike, Z: Any, s: float) -> npt.NDArray:
        """
        The cumulative hazard from the landmark ``s`` to ``x``, for a unit
        event-free at ``s`` with covariates ``Z`` known at ``s``. 0 for
        ``x <= s``; ``nan`` (with a warning) past the horizon ``s + w``.
        ``Z`` is one row for every ``x`` or one row per ``x``.
        """
        H, _, _, shape, _, _ = self._Hf(x, Z, s)
        return H.reshape(shape)[()]

    def sf(self, x: npt.ArrayLike, Z: Any, s: float) -> npt.NDArray:
        """
        The dynamic survival :math:`P(T > x \\mid T > s, Z(s))`, for ``x``
        from ``s`` to the horizon ``s + w`` (1 before ``s``; ``nan`` past
        the horizon, with a warning).
        """
        return np.exp(-self.Hf(x, Z, s))

    def ff(self, x: npt.ArrayLike, Z: Any, s: float) -> npt.NDArray:
        """
        The dynamic failure probability :math:`P(T \\le x \\mid T > s,
        Z(s))` (see :meth:`sf`).
        """
        return -np.expm1(-self.Hf(x, Z, s))

    def predict(
        self,
        s: npt.ArrayLike,
        Z: Any,
        window: float | None = None,
    ) -> npt.NDArray:
        """
        The dynamic prediction: the chance of the event within ``window``
        (default the fitted ``w``, at most it) of the landmark ``s``, for
        a unit event-free at ``s`` with covariates ``Z`` known at ``s``,
        :math:`P(T \\le s + w \\mid T > s, Z(s))`.

        ``s`` is one landmark or several; ``Z`` one covariate profile (a
        1-D row) or several (rows). The result has shape ``np.shape(s)``
        for one profile, ``np.shape(s) + (k,)`` for ``k`` profiles.
        """
        w = self._check_window(window)
        s_arr = np.asarray(s, dtype=float)
        rows, single = self._profiles(Z)
        out = np.empty((s_arr.size, rows.shape[0]))
        for m, sv in enumerate(s_arr.ravel()):
            out[m] = self.ff(np.full(rows.shape[0], sv + w), rows, sv)
        shape = s_arr.shape if single else s_arr.shape + (rows.shape[0],)
        return out.reshape(shape)[()]

    def _check_window(self, window: Any) -> float:
        if window is None:
            return self.window
        w = float(window)
        if not (0 < w <= self.window):
            raise ValueError(
                "'window' must be positive and at most the fitted window "
                "{:g}; got {!r}. Refit with a longer window to predict "
                "further ahead.".format(self.window, window)
            )
        return w

    def _profiles(self, Z: Any) -> tuple[npt.NDArray, bool]:
        import pandas as pd

        if isinstance(Z, pd.DataFrame):
            return Z[self.feature_names].to_numpy(dtype=float), False
        Z = np.asarray(Z, dtype=float)
        p = len(self.feature_names)
        if Z.ndim <= 1:
            if Z.size != p:
                raise ValueError(
                    "Z must have {} covariate value(s); got {}.".format(
                        p, Z.size
                    )
                )
            return Z.reshape(1, p), True
        return self._rows(Z, Z.shape[0]), False

    # -- bounds ---------------------------------------------------------------

    def _risk_parts(self, stratum: Any) -> dict:
        """At each event time of ``stratum`` (all rows for a pooled
        baseline): the Breslow increments of the baseline (at the mean of
        the columns), the cumulative sums the influence functions need,
        and each row's risk."""
        cache = self.__dict__.setdefault("_parts", {})
        if stratum in cache:
            return cache[stratum]
        st = self._stack
        X = self._X[:, self._kept]
        beta = np.asarray(self.cox.params, dtype=float)
        n = st["n"].astype(float)
        mean = (n[:, None] * X).sum(axis=0) / n.sum()
        lp = (X - mean) @ beta
        shift = lp.max()
        risk = n * np.exp(lp - shift)
        take = (
            np.ones(n.size, bool) if stratum is None else st["lm"] == stratum
        )
        x, tl, c = st["x"], st["L"], st["c"]
        ev = take & (c == 0)
        times = np.unique(x[ev])
        d = np.zeros(times.size)
        np.add.at(d, np.searchsorted(times, x[ev]), n[ev])
        # Rows at risk at t: tl < t <= x, from sorted x and tl.
        xs_order = np.argsort(x[take])
        tl_order = np.argsort(tl[take])
        r_t = risk[take]
        Xc = (X - mean)[take]

        def at_risk_sum(v: npt.NDArray) -> npt.NDArray:
            vx = v[xs_order]
            vt = v[tl_order]
            cx = np.concatenate(
                [np.cumsum(vx[::-1], axis=0)[::-1], 0 * vx[:1]]
            )
            ct = np.concatenate(
                [np.cumsum(vt[::-1], axis=0)[::-1], 0 * vt[:1]]
            )
            ix = np.searchsorted(x[take][xs_order], times, side="left")
            it = np.searchsorted(tl[take][tl_order], times, side="left")
            return cx[ix] - ct[it]

        S0 = at_risk_sum(r_t)
        S1 = at_risk_sum(r_t[:, None] * Xc)
        dL = d / S0
        parts = {
            "times": times,
            "S0": S0,
            "L": np.cumsum(dL),
            "G": np.cumsum(dL / S0),
            "Q": np.cumsum(dL[:, None] * S1 / S0[:, None], axis=0),
            "take": take,
            "risk": risk,
            "mean": mean,
        }
        cache[stratum] = parts
        return parts

    def _log_H_se(
        self, X: npt.NDArray, tc: npt.NDArray, stratum: Any, s: float
    ) -> npt.NDArray:
        """The robust standard error of the log cumulative hazard from
        ``s`` to each ``tc`` for the design rows ``X``: the infinitesimal
        jackknife, the rows' influences summed over each unit."""
        P = self._risk_parts(stratum)
        st = self._stack
        times = P["times"]

        def cum(arr: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
            idx = np.searchsorted(times, t, side="right") - 1
            pad = np.concatenate([np.zeros((1,) + arr.shape[1:]), arr])
            return pad[idx + 1]

        A = cum(P["L"], tc) - cum(P["L"], np.array([s]))
        q = cum(P["Q"], tc) - cum(P["Q"], np.array([s]))
        take = P["take"]
        x, tl, c, n = st["x"], st["L"], st["c"], st["n"].astype(float)
        D = self._influence_beta()
        # Baseline part, per row and query time (rows outside the
        # stratum have none).
        rows = np.flatnonzero(take)
        xr, tlr = x[rows], tl[rows]
        ev = c[rows] == 0
        S0_at = np.ones(rows.size)
        j = np.searchsorted(times, xr)
        ok = ev & (j < times.size)
        S0_at[ok] = P["S0"][j[ok]]
        hi = np.minimum(xr[:, None], tc[None, :])
        lo = np.maximum(tlr, s)[:, None]
        G_hi = cum(P["G"], hi.ravel()).reshape(hi.shape)
        G_lo = cum(P["G"], np.broadcast_to(lo, hi.shape).ravel()).reshape(
            hi.shape
        )
        own = np.where(
            ev[:, None] & (xr[:, None] > s) & (xr[:, None] <= tc[None, :]),
            (n[rows] / S0_at)[:, None],
            0.0,
        ) - P["risk"][rows][:, None] * np.where(hi > lo, G_hi - G_lo, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_A = np.where(A > 0, 1.0 / A, 0.0)
            # (rows, queries): baseline part / A, then the coefficients'
            # part, (X - mean - q / A)' D_r.
            lead = (X - P["mean"]) - q * inv_A[:, None]
        infl = D @ lead.T
        infl[rows] += own * inv_A[None, :]
        U = self._cluster(infl)
        se = np.sqrt(np.sum(U**2, axis=0))
        return np.where(A > 0, se, 0.0)

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        s: float,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Robust pointwise confidence bounds on the dynamic survival
        (:meth:`sf`, the default, as for every model), the dynamic
        prediction (:meth:`ff`, ``on="ff"``) or :meth:`Hf`, from the
        landmark ``s`` to ``x``.

        The standard error of :math:`\log \hat H(x \mid s, Z)` is the
        infinitesimal jackknife: each stacked row's influence on the
        baseline hazard over :math:`(s, x]` and on the coefficients,
        summed over the rows of each unit (a unit appears at several
        landmarks), and squared and added over the units. It is the
        robust variance that the coefficients' standard errors use, carried
        to the prediction; at tied times it takes Breslow's form of the
        baseline. The bound is normal on the scale of ``bound_type``:
        ``"log-log"`` (the default, :math:`H e^{\pm z\,\mathrm{se}}`),
        ``"log"`` or ``"plain"``, as for :meth:`~surpyval.CoxPH`'s
        ``cb``. This is ``method='wald'``, the default.

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
        Hinkley 1997, section 3.5; van Houwelingen 2007, section 3, for
        the landmark data, whose units appear at several landmarks): the
        units (each with every landmark row it has; a unit of count ``n``
        is ``n`` units) are drawn with replacement ``n_boot`` times (1000
        if left out, seeded by ``random_state``), the landmark model is
        refitted to each resample's stacked rows as ``fit`` fits them (the
        same landmarks, window, design, baseline and ties), and the bounds
        at each time are the ``alpha_ci / 2`` and ``1 - alpha_ci / 2``
        levels of the refits' ``on`` there, each the ``(n_boot + 1)
        p``-th smallest. A refit's value is missing, and left out of that
        time's interval, where it has none: the landmark's stratum has no
        unit in the resample, a coefficient it could not estimate is one
        ``Z`` uses (counted in one warning), or the time is past its own
        last observed time (no unit is at risk there). A resample that
        ``fit`` refuses (no unit at a landmark, no event, no coefficient
        estimable) is left out and counted in one warning.
        ``bound_type`` does not apply to it.

        A likelihood-ratio bound is refused: the stacked rows have no
        likelihood of their own (a pseudo-likelihood) to profile.

        Returns ``[lower, upper]`` on a last axis of 2 for two-sided
        bounds, one value per ``x`` otherwise.
        """
        method = check_bound_method(
            self,
            "cb",
            method,
            ("wald", "bootstrap"),
            lr="the stacked rows have no likelihood of their own to profile "
            "(a unit appears at several landmarks: a pseudo-likelihood)",
        )
        if method != "bootstrap":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, ("two-sided", "lower", "upper"))
        from surpyval.univariate.nonparametric._scales import scale_name

        bound_type = scale_name("LandmarkCox.cb", bound_type)
        check_option("bound_type", bound_type, ("log", "log-log", "plain"))
        check_alpha_ci(alpha_ci)
        H, X, tc, shape, stratum, s = self._Hf(x, Z, s)
        if H.size == 0:
            return np.empty(shape + ((2,) if bound == "two-sided" else ()))
        if method == "bootstrap":
            out = self._bootstrap_cb(
                H,
                Z,
                tc,
                stratum,
                s,
                on,
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
            return out.reshape(shape + out.shape[1:])[()]
        se_log = self._log_H_se(X, tc, stratum, s)
        se = np.where(np.isnan(H), np.nan, se_log * np.nan_to_num(H))
        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        H_lo, H_hi = _survival_bounds(H, se, z, bound_type)
        if bound != "two-sided":
            upper_H = (bound == "upper") != (on == "sf")
            H_lo = H_hi = H_hi if upper_H else H_lo
        if on == "Hf":
            lo, hi = H_lo, H_hi
        elif on == "sf":
            lo, hi = np.exp(-H_hi), np.exp(-H_lo)
        else:
            lo, hi = -np.expm1(-H_lo), -np.expm1(-H_hi)
        if bound == "two-sided":
            return np.stack([lo, hi], axis=-1).reshape(shape + (2,))
        return lo.reshape(shape)[()]

    def _resampling(self) -> Resampling:
        """The case bootstrap of the stacked rows (:mod:`surpyval._bootstrap`):
        the units drawn with replacement, each with every landmark row it
        has (a unit of count ``n`` as ``n`` units), and the landmark model
        refitted to the stacked rows drawn, as :meth:`fit` fits them."""
        from surpyval import CoxPH
        from surpyval.univariate.regression.proportional_hazards import (
            cox_ph,
        )

        st, X = self._stack, self._X
        n = np.asarray(st["n"]).astype(np.int64)
        # One row per unit: each stacked row repeated its count of times,
        # copy j of each of a unit's rows the same unit.
        rows = np.repeat(np.arange(n.size), n)
        copy = np.arange(rows.size) - np.repeat(np.cumsum(n) - n, n)
        pairs = np.column_stack([np.asarray(st["unit"])[rows], copy])
        units = np.unique(pairs, axis=0, return_inverse=True)[1].ravel()
        stratified = self.baseline == "stratified"

        def refit(resample: Resample) -> LandmarkCox:
            counts = np.bincount(rows, resample.counts, minlength=n.size)
            keep = counts > 0
            lm = st["lm"][keep]
            if np.unique(lm).size < self.landmarks.size:
                raise ValueError("A landmark has no unit at risk.")
            if not (st["c"][keep] == 0).any():
                raise ValueError("No event in any window.")
            args = dict(
                x=st["x"][keep],
                c=st["c"][keep],
                n=counts[keep].astype(float),
                tl=st["L"][keep],
                tie_method=self.tie_method,
                strata=lm if stratified else None,
            )
            with ignoring_warnings(), cox_ph.strata_set_internally():
                cox = CoxPH.fit(Z=X[keep], **args)
                kept = np.flatnonzero(~np.isnan(np.asarray(cox.params, float)))
                if kept.size == 0:
                    raise ValueError("No coefficient can be estimated.")
                if kept.size < X.shape[1]:
                    cox = CoxPH.fit(Z=X[keep][:, kept], **args)
            out = copy_module.copy(self)
            out.cox, out._kept = cox, kept
            return out

        return Resampling(np.ones(rows.size), refit, units=units)

    def _bootstrap_cb(
        self,
        H: npt.NDArray,
        Z: Any,
        tc: npt.NDArray,
        stratum: Any,
        s: float,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cb(method='bootstrap')`` at the clipped times ``tc`` from the
        landmark ``s`` (see :meth:`cb`); ``H`` is the estimate's, ``nan``
        where it has none."""
        from surpyval.univariate.regression.proportional_hazards._cox_bootstrap import (  # noqa: E501
            curve_draws,
            last_time,
            on_scale,
        )

        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        Zr = self._rows(Z, tc.size)
        X = self._design(Zr, np.full(Zr.shape[0], s))
        # Past the model's last time the curve holds its value there.
        q = np.minimum(tc, last_time(self.cox, stratum))
        start = np.full(q.size, s)
        given = () if stratum is None else (stratum,)

        def curve(fit: LandmarkCox) -> npt.NDArray:
            cox = fit.cox
            if cox.is_stratified and stratum not in cox.strata_baselines:
                return np.full(q.size, np.nan)
            Xk = X[:, fit._kept]
            out = cox.Hf(q, Xk, *given) - cox.Hf(start, Xk, *given)
            return np.where(np.isnan(H), np.nan, out)

        draws = curve_draws(
            self._resampling(),
            q,
            X != 0,
            on,
            n_boot,
            random_state,
            curve,
            lambda fit: ~np.isin(np.arange(X.shape[1]), fit._kept),
            lambda fit: last_time(fit.cox, stratum),
            list(self.parameter_names),
            ~np.isin(np.arange(X.shape[1]), self._kept),
        )
        return percentile_interval(
            draws,
            alpha_ci,
            bound,
            on_scale(curve(self), on),
            nan_skip=True,
            instead="method='wald'",
            alternative="method='wald'",
        )

    def table(
        self,
        Z: Any,
        landmarks: npt.ArrayLike | None = None,
        window: float | None = None,
        alpha_ci: float = 0.05,
        bound_type: str = "log-log",
    ) -> Any:
        """
        The dynamic prediction table: for each landmark (default: those
        fitted) and covariate profile (the rows of ``Z``; a DataFrame's
        index labels the profiles), the chance of the event within
        ``window`` (default the fitted ``w``) and its robust bounds.

        Returns a DataFrame with the columns ``landmark``, ``profile``,
        ``probability``, ``lower`` and ``upper``.
        """
        check_alpha_ci(alpha_ci)
        import pandas as pd

        w = self._check_window(window)
        s_all = (
            self.landmarks
            if landmarks is None
            else np.atleast_1d(np.asarray(landmarks, dtype=float))
        )
        rows, _ = self._profiles(Z)
        labels = (
            list(Z.index)
            if isinstance(Z, pd.DataFrame)
            else list(range(rows.shape[0]))
        )
        records = []
        for sv in s_all:
            t = np.full(rows.shape[0], sv + w)
            p = self.ff(t, rows, sv)
            b = self.cb(
                t, rows, sv, on="ff", alpha_ci=alpha_ci, bound_type=bound_type
            )
            for k, label in enumerate(labels):
                records.append(
                    {
                        "landmark": float(sv),
                        "profile": label,
                        "probability": float(p[k]),
                        "lower": float(b[k, 0]),
                        "upper": float(b[k, 1]),
                    }
                )
        return pd.DataFrame(records)

    # -- saving ---------------------------------------------------------------

    _model_tag = "LandmarkCox"
    _model_kind = "a landmark Cox model"
    _dict_notes = """
        The data and the settings of the fit, which is made again from
        them when the dictionary is read.
    """
    _fields = (
        Field("life", Codec(_saveable, _life_from_dict), attr="_life"),
        Field("at", TOLIST.reading(RAW.load), attr="landmarks"),
        Field("horizon", attr="window"),
        Field("baseline"),
        Field("degree", RAW.reading(int)),
        Field("varying", Codec(_natives, RAW.load)),
        Field("tie_method"),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> LandmarkCox:
        from surpyval.utils.no_maximum import fit_anyway

        life = values.pop("_life")
        # (one fitted anyway, with no finite maximum, is read back as it was)
        with ignoring_warnings(), fit_anyway():
            return cls._fit(
                Lives(life),
                life,
                values.pop("landmarks"),
                values.pop("window"),
                values.pop("baseline"),
                values.pop("degree"),
                None,
                values.pop("varying"),
                values.pop("tie_method"),
            )

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dictionary: the
        data and the settings of the fit, which :meth:`from_dict` makes
        again from them. A model with a basis of its own (``basis=``)
        cannot be saved, and says so.

        See Also
        --------
        from_dict, to_json, from_json
        """
        if self._basis is not None:
            raise ValueError(
                "A landmark model with a basis of its own (basis=) cannot "
                "be saved, as a function cannot be written to JSON: refit "
                "it, or use the polynomial basis (degree=)."
            )
        return declared_to_dict(self)

    def __repr__(self) -> str:
        lines = [
            "Landmark Cox model"
            + (" (supermodel)" if self.landmarks.size > 1 else ""),
            "Landmarks: {}".format(
                ", ".join(f"{v:g}" for v in self.landmarks)
            ),
            f"Window: {self.window:g}",
            f"Baseline: {self.baseline}",
            f"Units: {self.n_units}, stacked rows: {self.n_rows}",
            "Coefficients (robust standard errors, clustered on the unit):",
        ]
        se = self.standard_errors()
        for name, b, e in zip(self.parameter_names, self.params, se):
            lines.append(f"    {name}: {b:.6g} (se {e:.4g})")
        return "\n".join(lines)
