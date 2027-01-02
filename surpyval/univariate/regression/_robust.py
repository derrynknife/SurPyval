"""Robust ("sandwich") covariance of a fitted parametric regression.

The model-based covariance, the inverse of the observed information
:math:`A`, is right when the model is right and the rows are independent.
The sandwich

.. math::
    V = A^{-1} B A^{-1}, \\qquad B = \\sum_g s_g s_g^{\\top},

where :math:`s_g` is the score (the gradient of the log-likelihood) of
group :math:`g`, stays consistent when the distribution is wrong in
shape (Huber 1967; White 1982), and, with the groups the clusters of
correlated rows, when rows within a cluster are dependent (Liang and
Zeger 1986). With no clusters each unit is its own group: the HC0 form
of R's ``sandwich::sandwich`` and lifelines' ``robust=True``. No
small-sample factor is applied (as in both).

Counts are frequency weights, as the fit reads them: without clusters a
row with ``n = 3`` is three independent units (three groups), and with
clusters its three units share the row's label. Either way the result is
that of the data written out one row per unit.

The scores are the gradient of each row's own log-likelihood: the terms
of :func:`~surpyval.univariate.regression._likelihood.regression_neg_ll`
row by row, so every kind of censoring and truncation the fit takes is in
them. They are taken by automatic differentiation, as a weighted fit's
are, and by central differences where a baseline has no derivative to
give.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.untold import (
    carried,
    known_part,
    untold_of,
    with_untold,
)
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance

from ._likelihood import regression_row_ll

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

    from .parametric_regression_model import ParametricRegressionModel


def note_source_rows(
    data: SurpyvalData,
    rows_given: int,
    Z_given: npt.ArrayLike,
    order: npt.NDArray,
) -> None:
    """Record on ``data`` (the rows a fit runs on) which of the
    ``rows_given`` rows given to the fit each one is: rows with a missing
    covariate were dropped (``Z_given`` is the covariate array as given)
    and the rest put in ``order``. :func:`robust_covariance` reads it to
    match a cluster label given per row to the row it labels."""
    if len(data) == rows_given:
        kept = np.arange(rows_given)
    else:
        Z_arr = np.asarray(Z_given, dtype=float).reshape(rows_given, -1)
        # The rows drop_nonfinite_covariates kept (without its warning).
        kept = np.flatnonzero(np.isfinite(Z_arr).all(axis=1))
    data._source_rows = kept[np.asarray(order)]
    data._rows_given = rows_given


def row_log_likelihood(
    model: Any, data: SurpyvalData, *params: float
) -> npt.NDArray:
    """Each row's log-likelihood for one unit (not times its count), in
    the order of ``data``: ``n @ row_log_likelihood(...)`` is
    ``-regression_neg_ll(model, data, *params)``."""
    return regression_row_ll(model, data, *params)


def row_scores(
    model: ParametricRegressionModel,
    data: SurpyvalData,
    p_hat: npt.NDArray,
    free: list,
    step: npt.NDArray,
) -> npt.NDArray:
    """The ``(rows, len(p_hat))`` matrix of each row's score for one unit
    at ``p_hat``: the derivative of :func:`row_log_likelihood` in the
    ``free`` parameters, 0 in the others.

    By automatic differentiation (:func:`surpyval.utils.weights.row_scores`,
    one pass a parameter). A central difference (``step`` the free
    parameters') has few digits left in a narrow interval's row, whose
    log-likelihood is itself known to few; it stands where a derivative
    is refused (a baseline with none, such as one the user wrote) or not
    finite, or where the rows' do not add up to the gradient the fit was
    made with."""
    traced = _traced_scores(model, data, p_hat, free)
    if traced is None:
        return _scores_by_difference(model, data, p_hat, free, step)
    scores = np.zeros((len(data), len(p_hat)))
    scores[:, free] = traced
    return scores


#: How far the rows' scores may add up from the likelihood's gradient, as
#: a share of the sum of their sizes: rounding, against a missing term.
_ADDS_UP = 1e-6


def _traced_scores(
    model: ParametricRegressionModel,
    data: SurpyvalData,
    p_hat: npt.NDArray,
    free: list,
) -> npt.NDArray | None:
    """The ``(rows, len(free))`` scores by automatic differentiation;
    ``None`` where they are not to be had: the model has a function that
    cannot be differentiated, a score is not finite, or the scores do not
    add up to the gradient. (They are a derivative of the gradient in the
    rows' counts, so a function whose derivative is not itself traced
    would drop out of them and not of the gradient.)"""
    from autograd import grad

    from surpyval.utils.weights import row_scores as traced_row_scores
    from surpyval.utils.weights import with_counts

    fitter = model.model
    held = np.asarray(p_hat, dtype=float)

    def loglik(rows: Any, theta: Any) -> Any:
        full = list(held)
        for k, i in enumerate(free):
            full[i] = theta[k]
        return -fitter.neg_ll(rows, *full)

    try:
        scores = traced_row_scores(loglik, data, held[free])
        ones = with_counts(data, np.ones(len(data)))
        with np.errstate(all="ignore"):
            total = grad(lambda theta: loglik(ones, theta))(held[free])
    except (
        ArithmeticError,
        AttributeError,
        NotImplementedError,
        TypeError,
        ValueError,
    ):
        # (what autograd raises at a function it has no derivative of, or
        # that turns a traced value into a number)
        return None
    if not np.isfinite(scores).all():
        return None
    off = np.abs(scores.sum(axis=0) - total)
    if not np.all(off <= _ADDS_UP * np.abs(scores).sum(axis=0)):
        return None
    return scores


def _scores_by_difference(
    model: ParametricRegressionModel,
    data: SurpyvalData,
    p_hat: npt.NDArray,
    free: list,
    step: npt.NDArray,
) -> npt.NDArray:
    """:func:`row_scores` by central differences of ``step``."""
    scores = np.zeros((len(data), len(p_hat)))
    fitter = model.model
    with np.errstate(all="ignore"):
        for j, h in zip(free, step):
            up, down = p_hat.copy(), p_hat.copy()
            up[j] += h
            down[j] -= h
            scores[:, j] = (
                row_log_likelihood(fitter, data, *up)
                - row_log_likelihood(fitter, data, *down)
            ) / (2 * h)
    return scores


def _cluster_labels(
    model: ParametricRegressionModel, cluster: npt.ArrayLike
) -> npt.NDArray:
    """The cluster label of each row of ``model.data``, from ``cluster``,
    one label per row given to the fit."""
    data = model.data
    source = getattr(data, "_source_rows", None)
    rows_given = getattr(data, "_rows_given", len(data))
    labels = np.asarray(cluster)
    if labels.ndim != 1 or labels.shape[0] != rows_given:
        raise ValueError(
            "`cluster` must have one label per row given to the fit "
            "({}); got an array of shape {}. Pass the labels in the order "
            "of the rows given to `fit` (for `fit_from_df`, one per row of "
            "the DataFrame, such as `df['id']`).".format(
                rows_given, labels.shape
            )
        )
    if labels.dtype.kind == "f" and np.isnan(labels).any():
        raise ValueError(
            "`cluster` has {} missing label(s); give every row a cluster "
            "label (a row on its own can have a label of its own).".format(
                int(np.isnan(labels).sum())
            )
        )
    if source is None:
        if rows_given != len(data):
            raise ValueError(
                "`cluster` cannot be matched to the rows of this fit; "
                "refit the model to use clustered standard errors."
            )
        source = np.arange(rows_given)
    return labels[source]


def refuse_robust(model: ParametricRegressionModel) -> None:
    """Refuse a model the sandwich cannot be computed for, saying what to
    use instead."""
    if getattr(model, "penalty", None) is not None:
        raise ValueError(
            "Robust standard errors are not available for a penalised fit: "
            "the sandwich of a penalised estimate is not the covariance of "
            "an unbiased one, so intervals from it would not have their "
            "stated coverage. Refit the unpenalised model (fit) for "
            "inference."
        )
    if getattr(model, "is_tvc", False):
        raise ValueError(
            "Robust standard errors are not available for a fit_tvc model: "
            "its likelihood is over the episodes of each unit's covariate "
            "history, not over independent rows. Use param_cb(name, "
            "method='bootstrap') or method='lr' for bounds that do not "
            "rest on the model-based covariance."
        )
    if getattr(model, "_restored", False) or (
        getattr(model, "data", None) is None
        or getattr(model, "res", None) is None
    ):
        raise ValueError(
            "Robust standard errors need the data the model was fitted "
            "to, and this model has none (it was built from parameters or "
            "restored from a dict, which does not keep the data). Refit "
            "the model to the data."
        )


def _weighted_robust_covariance(
    model: ParametricRegressionModel,
    p_hat: npt.NDArray,
    center: npt.NDArray | None,
    free: list,
    cov: npt.NDArray,
    cluster: npt.ArrayLike | None,
) -> npt.NDArray:
    """The robust covariance of a fit with weights ``w``, in the
    parameterisation of ``p_hat`` (before any centring map). ``cov``, the
    model-based covariance of a weighted fit, is already the robust
    sandwich with each unit its own cluster, so it is the answer without
    ``cluster``. With ``cluster`` the sandwich is taken again from the
    inverse of the weighted information, with each cluster's sum of its
    rows' weighted scores ``n w s`` in the meat (R's ``survreg(...,
    weights = w, robust = TRUE)`` with ``cluster()``)."""
    if cluster is None:
        return cov
    labels = _cluster_labels(model, cluster)
    _, group = np.unique(labels, return_inverse=True)
    bread_free = model._inverse_information(p_hat, center, free)
    if bread_free is None:
        return np.full(cov.shape, np.nan)
    bread = np.zeros(cov.shape)
    bread[np.ix_(free, free)] = bread_free
    return model._robust_covariance(p_hat, center, free, bread, group)


def too_few_units_for_robust(
    model: ParametricRegressionModel,
    bread: npt.NDArray,
    scores: npt.NDArray,
    data: SurpyvalData,
    center: npt.NDArray | None,
) -> bool:
    """Whether the units of ``data`` are too few in number for a robust
    covariance with this ``bread``, about ``center``, as those of a weighted
    fit can be (``utils.weights.units_too_few``). That is said. So are the
    parameters that no unit tells of where the number is enough, which are
    kept for :func:`robust_inference_state`."""
    from surpyval.utils.weights import units_too_few, what_rows_are

    n, one = np.asarray(data.n, dtype=float), np.ones(len(data))
    rows = what_rows_are(data, np.asarray(data.Z))
    few = units_too_few(bread, scores, n, one, rows)
    if few is None:
        return False
    if few.different > few.parameters:
        _keep_untold(model, bread, scores, n, center, "unit")
        return False
    model._too_few_for_robust = few
    warn_no_covariance(
        "The model has no robust covariance: "
        f"{few.why('the robust standard errors')}. The robust "
        "standard errors and bounds are nan. Use more units that differ, or "
        "the standard errors without robust=."
    )
    return True


def one_cluster_for_robust(
    model: ParametricRegressionModel,
    bread: npt.NDArray,
    sums: npt.NDArray,
    center: npt.NDArray | None,
) -> bool:
    """Whether there is one cluster only, whose ``sums`` of its rows' scores
    are 0: then there is no robust covariance, and that is said.

    A cluster holds many units, so the parameters do not follow each cluster
    as they do each unit: all that binds the sums is that they add up to 0.
    That costs one cluster whatever the number of parameters is, so few
    clusters are not refused by a count of the parameters. (A column for each
    clinic with the clinics as clusters is a common analysis.) Where there
    are more clusters than parameters, a direction of which none tells, as of
    a treatment that one clinic alone gives, is kept as for units. Where
    there are not, some direction always is one, and it says nothing."""
    if len(sums) == 1:
        model._too_few_for_robust = 1
        warn_no_covariance(
            "The model has no robust covariance: the robust standard errors "
            "come from how the clusters differ from each other, and there is "
            "one cluster only. They and their bounds are nan. Give more "
            "clusters, or leave cluster= out if the units are independent."
        )
        return True
    if len(sums) > int(np.any(bread != 0, axis=0).sum()):
        _keep_untold(model, bread, sums, np.ones(len(sums)), center, "cluster")
    return False


def _keep_untold(
    model: ParametricRegressionModel,
    bread: npt.NDArray,
    scores: npt.NDArray,
    n: npt.NDArray,
    center: npt.NDArray | None,
    unit: str,
) -> None:
    """Keep with ``model`` what no ``unit`` tells of, and say it."""
    from surpyval.utils.weights import untold

    found = untold(bread, scores, n, np.ones(len(n)))
    if found is not None:
        model._untold_for_robust = (found, center)
        model._say_untold(unit)


def robust_inference_state(
    model: ParametricRegressionModel,
    cluster: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray]:
    """``(params, center, covariance)`` as ``model._inference_state()``
    gives them, the parameterisation every Wald bound is computed in (the
    centred fit's, behind a baseline reported at 0), with the sandwich in
    place of the model-based covariance: what ``cb``, ``quantile_cb`` and
    ``param_cb`` use with ``robust=True``. A model-based covariance that
    is not finite is returned as it is (its bounds are ``nan`` either
    way). It is ``nan``, with a warning, for one cluster, and without
    ``cluster`` for no more different units than parameters (#2500). What
    none of them tells of is carried with it (``utils.untold``)."""
    refuse_robust(model)
    model._too_few_for_robust = model._untold_for_robust = None
    if cluster is not None and getattr(model.data, "w", None) is not None:
        # (what the units do not tell of is said of the clusters below)
        with ignoring_warnings():
            p_hat, center, cov = model._inference_state()
        if not np.all(np.isfinite(cov)):
            p_hat, center, cov = model._inference_state()
    else:
        p_hat, center, cov = model._inference_state()
    if not np.all(np.isfinite(cov)):
        return p_hat, center, cov
    data = model.data
    if center is not None and np.any(center):
        from ._fit_skeleton import centred_copy

        data = centred_copy(data, center)
    names = model.parameter_names
    held = model._held()
    free = [i for i, nm in enumerate(names) if nm not in held]
    if getattr(model.data, "w", None) is not None:
        out = _weighted_robust_covariance(
            model, p_hat, center, free, cov, cluster
        )
    else:
        step = model._gradient_step(p_hat, cov)[free]
        scores = row_scores(model, data, p_hat, free, step)
        n = np.asarray(data.n, dtype=float)
        none = np.full(cov.shape, np.nan)
        if cluster is None:
            if too_few_units_for_robust(model, cov, scores, data, center):
                return p_hat, center, none
            meat = (n[:, None] * scores).T @ scores
        else:
            labels = _cluster_labels(model, cluster)
            _, group = np.unique(labels, return_inverse=True)
            sums = np.zeros((group.max() + 1, scores.shape[1]))
            np.add.at(sums, group, n[:, None] * scores)
            if one_cluster_for_robust(model, cov, sums, center):
                return p_hat, center, none
            meat = sums.T @ sums
        out = cov @ meat @ cov
    if model._untold_for_robust is not None:
        out = with_untold(out, model._untold_for_robust[0])
    return p_hat, center, out


def robust_covariance(
    model: ParametricRegressionModel,
    cluster: npt.ArrayLike | None = None,
) -> npt.NDArray:
    """The sandwich covariance of ``model.params`` (see the module), in
    the order of :attr:`parameter_names`, with the model-based
    covariance's conventions: a fixed parameter's row and column 0, an
    aliased coefficient's ``nan``."""
    from ._moment_fit import refuse_unless_by_likelihood

    refuse_unless_by_likelihood(model, "robust covariance")
    refuse_robust(model)
    _, _, out = robust_inference_state(model, cluster)
    if model._fit_centring is not None:
        out = carried(out, model._fit_centring[2])
    if model.aliased.size:
        out = with_untold(np.array(out, dtype=float), untold_of(out))
        out[model.k_dist + model.aliased, :] = np.nan
        out[:, model.k_dist + model.aliased] = np.nan
    return known_part(out)
