"""The coefficient path of a penalised fit, and the penalty an information
criterion chooses: :func:`penalty_path`.

A penalised fit (``fit(..., penalizer=...)``) needs a ``penalizer``. The
path fits the model over a grid of penalties, from the smallest one that
sets every coefficient to 0 down to a small fraction of it, and records
each fit's
coefficients, effective degrees of freedom, log-likelihood, AIC and BIC.
The AIC and BIC count the effective degrees of freedom of each fit (Gray
1992; the number of non-zero coefficients for the lasso), so they trade
the gain in likelihood against how much the penalty lets the
coefficients move; the penalty with the smallest criterion is the one
:meth:`PenaltyPath.best` returns.

The choice is a statistic of the data, as the penalty is: the chosen
model still has no standard errors or confidence bounds (choosing the
penalty from the same data is one more reason for that).

A path of weighted fits (``w``) has the coefficients, but no AIC or BIC
(``nan``), and choosing by them is refused, as the information criteria
of every weighted fit are: its pseudo-likelihood is not the likelihood of
the data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError
from surpyval.utils.warnings import ignoring_warnings

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

#: The criteria :meth:`PenaltyPath.best` chooses by.
CRITERIA = ("aic", "bic")


class PenaltyPath:
    """
    The fits of :func:`penalty_path`, one per penalty, largest penalty
    first.

    Attributes
    ----------
    penalizers : ndarray
        The penalties, decreasing.
    l1_ratio : float
        The ``l1_ratio`` of every fit.
    models : list
        The fitted models, in the order of ``penalizers``.
    coefficient_names : list of str
        The names of the penalised coefficients.
    coefficients : ndarray
        One row per penalty, one column per penalised coefficient, on the
        covariates' own scale.
    effective_df, neg_ll, aic, bic : ndarray
        Each fit's effective degrees of freedom (``penalty.effective_df``,
        which the criteria count), negative log-likelihood (the partial
        likelihood for a Cox model) and its ``aic()`` and ``bic()``
        (``nan`` for weighted fits, whose criteria are refused).
    groups : tuple or None
        With ``penalty_groups``, the label of each column's group (``None``
        for a column on its own); ``None`` without.
    nonzero_groups : ndarray or None
        With ``penalty_groups``, the number of groups not at 0 in each fit.
    weighted : bool
        Whether the fits were weighted (``w``).
    likelihood : bool
        Whether the model has a likelihood: Lin and Ying's additive
        hazards model has none, so its path has the coefficients and
        effective degrees of freedom but ``nan`` for ``neg_ll``, ``aic`` and
        ``bic``, and ``best`` refuses.

    Examples
    --------
    >>> from surpyval import CoxPH, penalty_path
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> path = penalty_path(
    ...     CoxPH.fit, df["week"], df[["fin", "age", "prio"]],
    ...     c=1 - df["arrest"], l1_ratio=1, n_penalties=5,
    ... )
    >>> len(path), path.coefficients.shape
    (5, (5, 3))
    >>> path.best("bic").penalty.effective_df
    3.0
    """

    def __init__(
        self, penalizers: npt.NDArray, l1_ratio: float, models: list
    ) -> None:
        self.penalizers = np.asarray(penalizers, dtype=float)
        self.l1_ratio = float(l1_ratio)
        self.models = list(models)
        names, _ = models[0]._penalised_coefficients()
        self.coefficient_names = list(names)
        self.coefficients = np.array(
            [m._penalised_coefficients()[1] for m in models], dtype=float
        )
        self.effective_df = np.array(
            [m.penalty.effective_df for m in models], dtype=float
        )
        self.groups: tuple | None = models[0].penalty.groups
        self.nonzero_groups: npt.NDArray | None = (
            None
            if self.groups is None
            else np.array([np.sum(m.penalty.group_norms > 0) for m in models])
        )
        from .regression_data import NoLikelihoodMixin

        # Lin and Ying's additive hazards model has no likelihood: its
        # path has the coefficients but no criteria.
        self.likelihood = not isinstance(models[0], NoLikelihoodMixin)
        self.neg_ll = (
            np.array([m.neg_ll() for m in models], dtype=float)
            if self.likelihood
            else np.full(len(models), np.nan)
        )
        self.weighted = bool(getattr(models[0], "weighted", False))
        if self.weighted or not self.likelihood:
            # Refused for a weighted fit (its pseudo-likelihood is not the
            # data's): nan here, and best() says why.
            self.aic = np.full(len(models), np.nan)
            self.bic = np.full(len(models), np.nan)
        else:
            self.aic = np.array([m.aic() for m in models], dtype=float)
            self.bic = np.array([m.bic() for m in models], dtype=float)

    def __len__(self) -> int:
        return self.penalizers.size

    def __repr__(self) -> str:
        if not self.likelihood:
            return (
                "Penalty path: {} fits, penalties from {:.4g} to {:.4g}, "
                "l1_ratio {:g}; no AIC or BIC (the model has no "
                "likelihood)".format(
                    len(self),
                    self.penalizers[0],
                    self.penalizers[-1],
                    self.l1_ratio,
                )
            )
        if self.weighted:
            return (
                "Penalty path: {} weighted fits, penalties from {:.4g} to "
                "{:.4g}, l1_ratio {:g}; no AIC or BIC for weighted "
                "fits".format(
                    len(self),
                    self.penalizers[0],
                    self.penalizers[-1],
                    self.l1_ratio,
                )
            )
        best = {c: self.best_penalizer(c) for c in CRITERIA}
        return (
            "Penalty path: {} penalties from {:.4g} to {:.4g}, l1_ratio "
            "{:g}; smallest AIC at penalizer {:.4g}, smallest BIC at "
            "penalizer {:.4g}".format(
                len(self),
                self.penalizers[0],
                self.penalizers[-1],
                self.l1_ratio,
                best["aic"],
                best["bic"],
            )
        )

    def table(self) -> pd.DataFrame:
        """
        One row per penalty: the ``penalizer``, the ``effective_df``, the
        number of ``nonzero`` coefficients, ``neg_ll``, ``aic`` and
        ``bic``; with ``penalty_groups``, the number of ``nonzero_groups``
        too.
        """
        import pandas as pd

        table = pd.DataFrame(
            {
                "penalizer": self.penalizers,
                "effective_df": self.effective_df,
                "nonzero": (self.coefficients != 0).sum(axis=1),
                "neg_ll": self.neg_ll,
                "aic": self.aic,
                "bic": self.bic,
            }
        )
        if self.nonzero_groups is not None:
            table.insert(3, "nonzero_groups", self.nonzero_groups)
        return table

    def _index(self, criterion: str) -> int:
        from surpyval.utils.validation import check_option

        check_option("criterion", criterion, CRITERIA)
        if not self.likelihood:
            raise ValueError(
                "Choosing the penalty by {}() needs a likelihood, and this "
                "model has none (Lin and Ying's estimator solves estimating "
                "equations). The path's coefficients and effective degrees "
                "of freedom are still given; choose the penalty from them, "
                "or fit a likelihood-based model to choose by AIC or "
                "BIC.".format(criterion)
            )
        if self.weighted:
            from surpyval.utils.weights import refuse_information_criterion

            raise refuse_information_criterion(
                f"Choosing the penalty by {criterion}()"
            )
        values = getattr(self, criterion)
        if not np.any(np.isfinite(values)):
            raise ValueError(
                "No fit on the path has a finite {}; check the fits' "
                "warnings.".format(criterion)
            )
        # The first (largest) penalty among equal values: the simpler fit.
        return int(np.nanargmin(np.where(np.isfinite(values), values, np.nan)))

    def best_penalizer(self, criterion: str = "bic") -> float:
        """The penalty whose fit has the smallest ``criterion``
        (``"aic"`` or ``"bic"``)."""
        return float(self.penalizers[self._index(criterion)])

    def best(self, criterion: str = "bic") -> Any:
        """The fitted model with the smallest ``criterion`` (``"aic"`` or
        ``"bic"``, the default). Like every penalised model it has no
        standard errors or bounds; for inference, refit the unpenalised
        model on the covariates it keeps."""
        return self.models[self._index(criterion)]

    def plot(self, ax: Axes | None = None) -> Axes:
        """The coefficient path: each coefficient against the penalty (on
        a log scale, decreasing to the right), with the penalties AIC and
        BIC choose marked."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for j, name in enumerate(self.coefficient_names):
            ax.plot(self.penalizers, self.coefficients[:, j], label=name)
        marks = (
            ()
            if self.weighted or not self.likelihood
            else (("aic", ":"), ("bic", "--"))
        )
        for criterion, style in marks:
            ax.axvline(
                self.best_penalizer(criterion),
                color="grey",
                linestyle=style,
                label=f"smallest {criterion.upper()}",
            )
        ax.set_xscale("log")
        if not ax.xaxis_inverted():
            ax.invert_xaxis()
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("penalizer")
        ax.set_ylabel("coefficient")
        ax.legend(fontsize="small")
        return ax


def _all_zero(model: Any) -> bool:
    """Whether every penalised coefficient (penalty above 0) is 0."""
    values = np.asarray(model._penalised_coefficients()[1], dtype=float)
    pen = np.asarray(model.penalty.penalizer, dtype=float)
    # A model with several coefficients per column (one row per cause)
    # repeats the columns' penalties.
    penalised = np.tile(pen, values.size // max(pen.size, 1)) > 0
    return bool(np.all(values[penalised] == 0))


def _largest_penalty(
    fit: Callable[[float, float], Any], l1_ratio: float
) -> float:
    """The smallest penalty at which the fit with ``l1_ratio`` (at least
    0.001, as glmnet's for a ridge path) sets every coefficient to 0, to
    six digits (relative 1e-6, from above): by doubling from 1, then
    bisection on the log scale."""
    a = max(l1_ratio, 1e-3)
    lo, hi = None, None
    lam = 1.0
    for _ in range(80):
        if _all_zero(fit(lam, a)):
            hi = lam
            if lo is not None:
                break
            lam /= 2
        else:
            lo = lam
            if hi is not None:
                break
            lam *= 2
    if lo is None or hi is None:
        raise ValueError(
            "Could not find a penalty that sets every coefficient to 0 "
            "(searched from {:.3g} to {:.3g}); give `penalizers`.".format(
                2.0**-80, 2.0**80
            )
        )
    while hi / lo > 1 + 1e-6:
        mid = float(np.sqrt(lo * hi))
        if _all_zero(fit(mid, a)):
            hi = mid
        else:
            lo = mid
    return hi


def _adaptive_weights(
    fit_penalised: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    adaptive: Any,
    power: float,
    l1_ratio: float,
) -> npt.NDArray:
    """The adaptive lasso's penalty factors, ``1 / |b_j s_j|**power``:
    ``b`` the initial coefficients (``adaptive``: ``True`` for the fit at
    ``penalizer=0``, a penalised model, or an array) and ``s`` the scale
    the fit divides each column by (1 without standardisation). With
    ``penalty_groups`` in ``kwargs``, each group's factor is
    ``1 / |gamma_g|**power``, the length of its initial coefficients as the
    penalty measures it (:class:`~surpyval.univariate.regression.\
_penalised.Penalty`'s ``group_norms``)."""
    if not (np.isfinite(power) and power > 0):
        raise ValueError(
            "`adaptive_power` must be a finite value above 0; got "
            "{!r}.".format(power)
        )
    if adaptive is True:
        instead = (
            "Give a ridge fit instead, adaptive=fit(..., penalizer=0.1, "
            "l1_ratio=0), or an array of initial coefficients."
        )
        try:
            initial = fit_penalised(*args, penalizer=0.0, **kwargs)
        except NoFiniteMaximumError as refusal:
            raise NoFiniteMaximumError(
                "adaptive=True takes the unpenalised fit's coefficients as "
                "the initial estimates, and that fit has no maximum: the "
                f"covariates separate the data. {instead}"
            ) from refusal
        if getattr(
            initial, "maximum", "verified"
        ) not in PASSED_CHECKS or not (
            np.all(np.isfinite(initial._penalised_coefficients()[1]))
        ):
            raise ValueError(
                "adaptive=True takes the unpenalised fit's coefficients as "
                "the initial estimates, and that fit has no verified "
                "maximum (maximum={!r}): with more covariates than the "
                "data support, or separation, it does not exist. {}".format(
                    getattr(initial, "maximum", None), instead
                )
            )
    else:
        initial = adaptive
    if kwargs.get("penalty_groups") is not None:
        return _adaptive_group_weights(
            initial, kwargs["penalty_groups"], power
        )
    if getattr(initial, "penalty", None) is not None:
        b = np.asarray(initial._penalised_coefficients()[1], dtype=float)
    elif hasattr(initial, "params"):
        raise ValueError(
            "`adaptive` takes a penalised model (fitted with `penalizer`, "
            "0 for the unpenalised estimates), True, or an array of one "
            "initial coefficient per column; this model was fitted "
            "without a penalty, so which of its parameters are the "
            "coefficients is not known. Give adaptive=True."
        )
    else:
        b = np.asarray(initial, dtype=float)
    # The scale the fits divide each column by: from a fit at a penalty
    # that sets every coefficient to 0, quickly.
    probe = (
        initial
        if getattr(initial, "penalty", None) is not None
        and bool(initial.penalty.standardise)
        == bool(kwargs.get("standardise", True))
        else fit_penalised(*args, penalizer=1e6, l1_ratio=1.0, **kwargs)
    )
    scale = np.asarray(probe.penalty.scale, dtype=float)
    if b.ndim != 1 or b.size != scale.size:
        raise ValueError(
            "The adaptive lasso needs one initial coefficient per covariate "
            "column ({}); got {}. (A model with several coefficients per "
            "column, such as a competing-risks fit, takes "
            "`penalty_factor` per column instead.)".format(scale.size, b.size)
        )
    if not np.all(np.isfinite(b)) or np.any(b == 0):
        zero = np.flatnonzero(~np.isfinite(b) | (b == 0)).tolist()
        raise ValueError(
            "The adaptive lasso's weight 1/|b| needs every initial "
            "coefficient finite and not 0; columns {} are not. An initial "
            "coefficient of 0 leaves its column out of the model: drop "
            "those columns from `Z`, or take a ridge fit as the initial "
            "estimates.".format(zero)
        )
    return 1.0 / np.abs(b * scale) ** float(power)


def _adaptive_group_weights(
    initial: Any, penalty_groups: Any, power: float
) -> npt.NDArray:
    """:func:`_adaptive_weights` with ``penalty_groups``: one factor per
    column, the same within a group."""
    from ._aliasing import formula_terms
    from ._group_penalty import group_columns, resolve_groups

    penalty = getattr(initial, "penalty", None)
    names = getattr(initial, "feature_names", None)
    terms = formula_terms(names, getattr(initial, "_model_spec", None))
    if (
        penalty is None
        or penalty.groups is None
        or penalty.groups
        != resolve_groups(penalty_groups, len(penalty.groups), names, terms)
    ):
        raise ValueError(
            "With `penalty_groups`, `adaptive` takes True (the fit at "
            "penalizer=0) or a model fitted with the same `penalty_groups`: "
            "a group's factor is one over the length of its coefficients "
            "(`penalty.group_norms`), which only such a fit has. Give one of "
            "those, or your own factors as `penalty_factor`, the same for "
            "the columns of a group."
        )
    norms = np.asarray(penalty.group_norms, dtype=float)
    groups = group_columns(penalty.groups)
    out = np.empty(len(penalty.groups))
    for columns, size in zip(groups, norms):
        if not (np.isfinite(size) and size > 0):
            raise ValueError(
                "The adaptive group lasso needs every group's initial "
                "coefficients not all 0; those of columns {} are. Leave "
                "the group out of `Z`, or start from a fit that keeps "
                "it.".format(columns.tolist())
            )
        out[columns] = 1.0 / size ** float(power)
    return out


def penalty_path(
    fit_penalised: Callable[..., Any],
    *args: Any,
    penalizers: npt.ArrayLike | None = None,
    l1_ratio: float | None = None,
    n_penalties: int = 20,
    min_ratio: float = 1e-3,
    penalty_factor: npt.ArrayLike | None = None,
    adaptive: Any = None,
    adaptive_power: float = 1.0,
    **kwargs: Any,
) -> PenaltyPath:
    """
    Fit a penalised model over a path of penalties, and choose the penalty
    by AIC or BIC.

    ``fit_penalised`` is any fit that takes a ``penalizer`` (``CoxPH.fit``,
    ``WeibullAFT.fit``, ``CoxPH.fit_tvc``, ``ProportionalIntensityHPP.fit``,
    ...; the ``fit_penalised`` methods, deprecated in v0.30, still work);
    a ``fit_from_df`` with its columns works as well
    (``penalty_groups="terms"`` then groups the columns of each term of its
    ``formula``);
    ``args`` and ``kwargs`` are passed to it (the data, ``standardise``,
    ``tie_method``, ...), with each penalty of the path as its
    ``penalizer``. Every fit starts afresh, so each is the same model the
    fit gives at that penalty.

    Without ``penalizers`` the path is glmnet's: ``n_penalties`` penalties
    evenly spaced on the log scale from the smallest penalty that sets every
    coefficient to 0 (found by search, to six digits; for a ridge
    path, the one for ``l1_ratio=0.001``, as glmnet) down to ``min_ratio``
    times it. A ridge fit at that penalty is small but not 0 (glmnet
    reports its first ridge fit as 0). Columns with a ``penalty_factor``
    of 0 are left out of the search: they are never 0.

    Parameters
    ----------
    fit_penalised : callable
        A fit that takes a ``penalizer``, such as ``CoxPH.fit``.
    *args, **kwargs
        The arguments of the fit other than ``penalizer`` and
        ``l1_ratio``.
    penalizers : array_like, optional
        The penalties, instead of the default path; sorted, largest
        first.
    l1_ratio : float, optional
        The ``l1_ratio`` of every fit: 0 (ridge, the default) to 1 (lasso).
        With ``penalty_groups`` the default is 1, the group lasso.
    n_penalties : int, optional
        The number of penalties of the default path. Default 20.
    min_ratio : float, optional
        The smallest penalty of the default path as a fraction of the
        largest. Default 0.001.
    penalty_factor : array_like, optional
        One factor per covariate column, multiplying the penalty for that
        column's coefficient (0 leaves it unpenalised), as glmnet's
        ``penalty.factor``. Default 1 for every column. With
        ``penalty_groups``, the same for the columns of one group.
    adaptive : bool, model or array_like, optional
        The adaptive lasso (Zou 2006; Zhang and Lu 2007 for the Cox
        model): each column's penalty is multiplied by ``1 /
        |b_j|**adaptive_power``, ``b`` initial estimates of the
        coefficients, so a strong effect is shrunk less than a weak one.
        ``True`` takes the unpenalised estimates (the fit with
        ``penalizer=0``, Zhang and Lu's choice); a penalised model (such
        as a ridge fit, ``CoxPH.fit(..., penalizer=0.1)``, for more
        covariates than the unpenalised fit takes) or an array of one
        coefficient per column, on the covariates' own scale, gives
        others. With ``standardise=True`` (the fit's default) the weights
        are of the standardised coefficients, ``1 / |b_j s_j|``, so the
        path does not depend on the covariates' units. They multiply any
        ``penalty_factor``. Use ``l1_ratio=1``. With ``penalty_groups``
        (an argument of the fit) a group's penalty is multiplied by one
        over the length of its initial coefficients, as the penalty
        measures it, to ``adaptive_power``; ``adaptive`` is then ``True``
        or a model fitted with the same groups.
    adaptive_power : float, optional
        The power of the adaptive weights, :math:`\\gamma`, above 0.
        Default 1.

    Returns
    -------
    PenaltyPath
        Each fit, with ``table()``, ``best(criterion)``,
        ``best_penalizer(criterion)`` and ``plot()``.

    Examples
    --------
    >>> from surpyval import CoxPH, penalty_path
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> cols = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]
    >>> path = penalty_path(
    ...     CoxPH.fit, df["week"], df[cols], c=1 - df["arrest"],
    ...     l1_ratio=1, n_penalties=10,
    ... )
    >>> path.table()[["penalizer", "nonzero"]].round(4).head(3)
       penalizer  nonzero
    0     0.0886        0
    1     0.0411        4
    2     0.0191        6
    >>> round(path.best_penalizer("bic"), 4)
    0.0411
    """
    if "penalizer" in kwargs:
        raise ValueError(
            "penalty_path sets each fit's `penalizer` itself; give the "
            "penalties as `penalizers` (or leave them to the default "
            "path)."
        )
    if l1_ratio is None:
        l1_ratio = 0.0 if kwargs.get("penalty_groups") is None else 1.0
    a = float(l1_ratio)
    factor = None if penalty_factor is None else np.asarray(penalty_factor)
    if factor is not None and (
        factor.ndim != 1
        or not np.all(np.isfinite(factor))
        or np.any(factor < 0)
    ):
        raise ValueError(
            "`penalty_factor` must be one finite value at least 0 per "
            "covariate column; got {!r}.".format(penalty_factor)
        )

    if adaptive is not None and adaptive is not False:
        weights = _adaptive_weights(
            fit_penalised, args, kwargs, adaptive, adaptive_power, a
        )
        factor = weights if factor is None else factor * weights

    def fit(lam: float, ratio: float) -> Any:
        pen: Any = lam if factor is None else lam * factor
        return fit_penalised(*args, penalizer=pen, l1_ratio=ratio, **kwargs)

    if penalizers is None:
        if int(n_penalties) != n_penalties or n_penalties < 2:
            raise ValueError(
                "`n_penalties` must be a whole number at least 2; got "
                "{!r}.".format(n_penalties)
            )
        if not 0 < min_ratio < 1:
            raise ValueError(
                "`min_ratio` must be between 0 and 1; got {!r}.".format(
                    min_ratio
                )
            )
        with ignoring_warnings():
            # The search's fits are not reported; the path's are.
            top = _largest_penalty(fit, a)
        grid = top * np.geomspace(1.0, min_ratio, int(n_penalties))
    else:
        grid = np.sort(np.atleast_1d(np.asarray(penalizers, dtype=float)))[
            ::-1
        ]
        if grid.size == 0 or not np.all(np.isfinite(grid)) or grid[-1] < 0:
            raise ValueError(
                "`penalizers` must be finite values at least 0; got "
                "{!r}.".format(penalizers)
            )
    models = [fit(float(lam), a) for lam in grid]
    return PenaltyPath(grid, a, models)
