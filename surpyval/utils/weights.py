"""Sampling, propensity and censoring weights, ``w``.

A count ``n`` says how many identical units a row records; a weight ``w``
says how many units of the population each of them *stands for* (a
sampling weight), or how much it is up- or down-weighted to undo a bias
(an inverse-probability weight). The two are different kinds of number
and are kept apart: ``n`` stays a whole-number count, and ``w`` is any
positive finite number, given beside it.

With weights the estimates are the weighted ones (each row's contribution
to a likelihood, or to the numbers at risk and of deaths, is multiplied
by ``n * w``), but the classical variances are not valid: they would treat
a weight of 2.5 as 2.5 units seen, so intervals would depend on how the
weights happen to be scaled. A weighted fit therefore always takes a
robust (sandwich, or infinitesimal-jackknife) variance, with no option of
the classical one, and refuses each bound that weights would make invalid,
saying what to use instead. This module holds what those fits share: the
check of ``w``, the effective sample size, the refusals and their wording,
the per-row scores of a likelihood and the sandwich itself.
"""

from __future__ import annotations

import copy
import inspect
import warnings
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple, overload

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

#: Below this effective sample size a weighted fit warns that its robust
#: variance may be poor.
SMALL_EFFECTIVE_SIZE = 20


def check_weights(w: Any, k: int) -> npt.NDArray:
    """``w`` as a float array of ``k`` positive finite weights (a scalar
    is the weight of every row), refusing anything else by name."""
    try:
        arr = np.asarray(w, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "The weights 'w' must be numbers, one positive finite weight "
            "per row."
        ) from None
    if arr.ndim == 0:
        arr = np.full(k, float(arr))
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError("The weights 'w' must be one dimensional.")
    if arr.shape[0] != k:
        raise ValueError(
            f"'w' has {arr.shape[0]} weights for {k} rows: give one weight "
            "per row (or one weight for every row)."
        )
    if np.isnan(arr).any():
        raise ValueError(
            "The weights 'w' cannot contain NaN values: drop the rows "
            "without a weight, or give them one."
        )
    if not (np.isfinite(arr) & (arr > 0)).all():
        bad = arr[~(np.isfinite(arr) & (arr > 0))]
        raise ValueError(
            "The weights 'w' must be positive and finite; got "
            f"{bad[:5].tolist()}. A unit with weight 0 stands for nobody: "
            "leave its row out."
        )
    return arr


def effective_sample_size(n: npt.ArrayLike, w: npt.ArrayLike) -> float:
    """Kish's effective sample size of rows counted ``n`` and weighted
    ``w``: ``(sum n w)^2 / sum n w^2``. It is ``sum n`` with equal
    weights, and smaller the more uneven the weights are."""
    n_arr = np.asarray(n, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    return float(np.sum(n_arr * w_arr) ** 2 / np.sum(n_arr * w_arr**2))


def mean_weight(n: npt.ArrayLike, w: npt.ArrayLike | None) -> float:
    """The mean weight of the units of rows counted ``n`` and weighted
    ``w``, ``sum n w / sum n``; 1 without weights (``w=None``)."""
    if w is None:
        return 1.0
    n = np.asarray(n, dtype=float)
    return float(np.sum(n * np.asarray(w, dtype=float)) / np.sum(n))


@overload
def as_weighted(
    value: float, n: npt.ArrayLike, w: npt.ArrayLike | None
) -> float: ...


@overload
def as_weighted(
    value: None, n: npt.ArrayLike, w: npt.ArrayLike | None
) -> None: ...


def as_weighted(
    value: float | None, n: npt.ArrayLike, w: npt.ArrayLike | None
) -> float | None:
    """A log-likelihood, or a difference of two, of the weights scaled to a
    mean of 1, as it is with the weights ``w`` as given: what a model
    reports (``neg_ll()``, as R's ``survreg``, and ``maximum_gap``).
    ``None`` stays ``None``.

    A fit is searched, and proven, with the scaled weights
    (``SurpyvalData.likelihood_weights``): the size of the weights says
    nothing of the data, so it must not decide what is said of the fit.
    Every model states its numbers through here.

    Examples
    --------
    >>> from surpyval.utils.weights import as_weighted
    >>> as_weighted(0.25, [1, 3], [10.0, 50.0]), as_weighted(0.25, [1], None)
    (10.0, 0.25)
    """
    return None if value is None else float(value) * mean_weight(n, w)


def warn_if_few_effective(n: npt.ArrayLike, w: npt.ArrayLike) -> None:
    """One warning where the effective sample size is small, below
    :data:`SMALL_EFFECTIVE_SIZE`, since the robust variance is then
    poor."""
    ess = effective_sample_size(n, w)
    units = int(np.sum(np.asarray(n)))
    if ess < SMALL_EFFECTIVE_SIZE:
        warnings.warn(
            f"The weights leave an effective sample size of {ess:.3g} "
            f"(of {units} units): with so few effective units "
            "the robust (sandwich) variance, and every interval built on "
            "it, can be poor. Check whether a few units carry most of the "
            "weight.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


#: The start of :func:`warn_if_few_effective`'s message, for
#: :func:`few_effective_said_later`.
FEW_EFFECTIVE = "The weights leave an effective sample size"


@contextmanager
def few_effective_said_later() -> Iterator[None]:
    """Silence :func:`warn_if_few_effective` inside a step whose fit
    warns of it itself afterwards (a regression's start from the
    baseline's weighted fit), so that it is said once (principle 22)."""
    with ignoring_warnings(UserWarning, FEW_EFFECTIVE):
        yield


class WeightedRefusal(ValueError):
    """A bound or method that sampling weights would make invalid."""


def refuse_weighted(what: str, why: str, instead: str) -> WeightedRefusal:
    """The refusal of ``what`` for a fit with weights ``w``: what it is,
    why weights make it invalid, and what to use instead."""
    return WeightedRefusal(
        f"{what} is not available for a fit with weights (w): {why}. "
        f"{instead}"
    )


#: The reasons and the alternatives the refusals name, shared so that the
#: same bound is refused in the same words everywhere.
NOT_A_LIKELIHOOD = (
    "a weighted fit maximises a pseudo-likelihood (each row's term "
    "multiplied by its weight), which is not the likelihood of the data, "
    "so its value cannot be compared between models"
)
USE_WALD = (
    "Use the Wald bounds, which use the robust (sandwich) covariance of "
    "the weighted fit (method='wald', the default)."
)
LR_WHY = (
    "the likelihood-ratio statistic of a weighted (pseudo) likelihood is "
    "not chi-squared"
)
BOOT_WHY = (
    "the case bootstrap, which resamples the units with their weights, is "
    "built only for the bounds that offer method='bootstrap' (a parametric "
    "distribution's cb, cs_cb, param_cb, quantile_cb, mean_cb, mrl_cb and "
    "rmst_cb, and a "
    "parametric regression's), and this bound has none"
)


def refuse_weighted_data(data: Any, what: str, why: str, instead: str) -> None:
    """Refuse weighted ``data`` (a ``SurpyvalData`` with weights ``w``,
    or a model fitted with them) in ``what``, which does not take weights
    yet and would otherwise drop them or read them as counts: why, and
    what to use instead."""
    if getattr(data, "w", None) is None and not getattr(
        data, "weighted", False
    ):
        return
    raise WeightedRefusal(
        f"{what} does not take weights (w), which this "
        f"{type(data).__name__} holds: {why}. {instead}"
    )


#: The fitters that take weights ``w``, for the refusals that name them.
TAKES_WEIGHTS = (
    "KaplanMeier, NelsonAalen, FlemingHarrington, Turnbull, the parametric "
    "distributions (Weibull.fit and the others, by maximum likelihood), "
    "the parametric regressions (WeibullPH, WeibullAFT, ...) and CoxPH, "
    "with their penalised fits (penalizer=), distributional regression "
    "(WeibullDistributional, ...), RoystonParmarPH and RoystonParmarPO, "
    "AalenAdditive, CompetingRisks (the Aalen-Johansen cumulative "
    "incidence), FineGray and CompetingRisksProportionalHazards"
)


def refuse_unsupported_weights(
    owner: Any,
    qualname: str = "fit",
    argument: str = "w",
    module: str | None = None,
) -> WeightedRefusal:
    """The refusal of ``w=`` by the ``fit`` of ``owner`` (a fitter, or
    its class), which takes no weights: a ``ValueError`` naming ``w``, the
    fitter, and the fitters that take weights, in place of Python's
    ``TypeError`` for an unexpected keyword (principle 2). ``qualname``,
    the method's, names the fitter where ``owner`` is not one (the first
    argument of a fit called on its class), and ``argument`` is the one
    refused (``w``, or ``w_col`` of a ``fit_from_df``), and ``module`` the
    method's module, where ``owner`` may not be the fitter.

    Examples
    --------
    >>> from surpyval import BuckleyJames
    >>> try:
    ...     BuckleyJames.fit([1, 2, 3], [[0], [1], [0]], w=[1, 2, 1])
    ... except ValueError as error:
    ...     print(str(error)[:47])
    BuckleyJames.fit does not take weights (w) yet:
    """
    from surpyval.utils.ways_out import SAMPLED, public_name

    name = public_name(owner, qualname)
    method = qualname.rsplit(".", 1)[-1]
    fit = getattr(owner, "fit", None)
    takes: Collection[str] = ()
    if fit is not None:
        try:
            takes = inspect.signature(fit).parameters
        except (TypeError, ValueError):
            pass
    # (a fit with no counts of its own is not sent to them, nor one of
    # events of units, whose counts are those of a range of time: told by
    # its arguments, or by the method's module where the owner is not the
    # fitter, a fit that takes the data first)
    recurrent = "i" in takes and not {"s", "state", "y"} & set(takes)
    recurrent = recurrent or any(
        str(where).startswith("surpyval.recurrent")
        for where in (getattr(owner, "__module__", ""), module or "")
    )
    counts = " (identical units can be given as counts, n)"
    counts = counts if "n" in takes or not takes else ""
    if method != "fit" and fit is not None:
        weighted = "w" in takes and not getattr(
            owner, "_refuses_weights", False
        )
        if weighted and method in SAMPLED:
            return WeightedRefusal(
                f"{name}.{method} does not take weights ({argument}): the "
                "weights of a sampled cohort follow from how it was drawn. "
                f"For the whole cohort, with weights of your own, use "
                f"{name}.fit(x, Z, c=c, w=w)."
            )
        if weighted and method.endswith("_from_df"):
            return WeightedRefusal(
                f"{name}.{method} does not take weights ({argument}) yet, "
                f"but {name}.fit does: pass the columns as arrays, "
                f"{name}.fit(..., w=df[{argument}])."
            )
    if recurrent:
        return WeightedRefusal(
            f"{name}.{method} does not take weights ({argument}) yet: no "
            f"model of repeated events does. Fit it without {argument}, or "
            "give the time to each unit's first event to a model of one life "
            f"that takes w: {TAKES_WEIGHTS}."
        )
    return WeightedRefusal(
        f"{name}.{method} does not take weights ({argument}) yet: weighted "
        f"fitting is not built for this model. Fit it without "
        f"{argument}{counts}, or, for weighted data, use one of the models "
        f"that take w: {TAKES_WEIGHTS}."
    )


#: Why a Bayesian fit refuses weighted data, and what to use instead.
BAYES_WHY = (
    "a posterior from the likelihood with each row raised to its weight "
    "treats the weights as units seen, so its credible intervals would "
    "depend on how the weights are scaled, and weighted Bayesian fitting "
    "is not built yet"
)
BAYES_INSTEAD = (
    "Fit by maximum likelihood with the weights (Weibull.fit(data)), "
    "whose robust covariance gives valid Wald intervals, or fit the data "
    "without its weights (SurpyvalData(data.x, data.c, data.n, data.t))."
)


def refuse_lr(what: str = "A likelihood-ratio bound") -> WeightedRefusal:
    return refuse_weighted(what, LR_WHY, USE_WALD)


def refuse_bootstrap(what: str = "A bootstrap bound") -> WeightedRefusal:
    return refuse_weighted(what, BOOT_WHY, USE_WALD)


def refuse_weighted_diagnosis(model: Any) -> None:
    """Refuse the ``diagnose()`` of a model fitted with weights: its tests
    compare the fit's likelihood with other fits', which a weighted
    pseudo-likelihood does not allow (against refits without the weights,
    each p value was 0). A model with no distribution has checks of its
    own, which refuse the weights themselves."""
    if not getattr(model, "weighted", False) or not (
        hasattr(model, "distribution") or hasattr(model, "dist")
    ):
        return
    regression = "Z" in inspect.signature(model.sf).parameters
    form = " and the covariates' form" if regression else ""
    raise refuse_weighted(
        "diagnose()",
        LR_WHY + ", and a weighted fit's AIC cannot be compared with another "
        "model's",
        "Use diagnose() on the fit without w to check the distribution"
        f"{form}, as a guide only, and param_cb(name) (with the robust "
        "covariance of the weighted fit) for the weighted estimates.",
    )


def refuse_information_criterion(name: str) -> WeightedRefusal:
    return refuse_weighted(
        name,
        NOT_A_LIKELIHOOD,
        "Compare weighted models by their predictions or a weighted "
        "goodness-of-fit check instead, or choose the distribution on the "
        "unweighted data.",
    )


def with_counts(data: Any, v: Any) -> Any:
    """A shallow copy of a ``SurpyvalData`` whose likelihood arrays take
    their counts from ``v`` (one value per row of the data), each
    truncated row with its own window: the likelihoods are linear in these
    counts, so the gradient of a likelihood in ``v`` is the vector of the
    rows' own log-likelihoods. ``v`` may be traced by autograd."""
    out = copy.copy(data)
    out.n_o = v[data.mask_o]
    out.n_r = v[data.mask_r]
    out.n_l = v[data.mask_l]
    out.n_i = v[data.mask_i]
    out.n_t = v[data.truncated_mask]
    # One window per truncated row (not per distinct window), so that
    # each row's truncation term is its own.
    out.tl_unique = data.x_tl
    out.tr_unique = data.x_tr
    out.n_t_unique = out.n_t
    return out


def row_scores(
    loglik: Callable[[Any, npt.NDArray], Any],
    data: Any,
    theta: npt.ArrayLike,
) -> npt.NDArray:
    """The score of each row of ``data`` for one unit of it: ``S[i, k]``,
    the derivative in ``theta[k]`` of row ``i``'s log-likelihood, where
    ``loglik(data, theta)`` is a log-likelihood whose rows enter through
    their counts (``n_o``, ``n_r``, ... as :func:`with_counts` sets them).

    Taken by autograd as the jacobian, in the counts ``v``, of the
    gradient in ``theta`` (the gradient is linear in ``v``): one reverse
    pass per parameter, not per row."""
    from autograd import grad, jacobian

    theta = np.asarray(theta, dtype=float)
    v0 = np.ones(len(data.n))

    def gradient(v: Any) -> Any:
        return grad(lambda th: loglik(with_counts(data, v), th))(theta)

    with np.errstate(all="ignore"):
        scores_t = jacobian(gradient)(v0)
    return np.asarray(scores_t, dtype=float).T


def sandwich(
    bread: npt.NDArray,
    scores: npt.NDArray,
    n: npt.ArrayLike,
    w: npt.ArrayLike,
) -> npt.NDArray:
    """The robust covariance ``B M B``: ``bread`` the inverse of the
    weighted information (the Hessian of the weighted negative
    log-likelihood), ``M = sum_i n_i w_i^2 s_i s_i'`` the meat from the
    rows' scores ``s_i`` (one unit of each), counts ``n`` and weights
    ``w`` (Huber, 1967; Binder, 1983). Rows of ``bread`` that are zero
    (held parameters) stay zero."""
    factor = np.asarray(n, dtype=float) * np.asarray(w, dtype=float) ** 2
    meat = (scores * factor[:, None]).T @ scores
    out = bread @ meat @ bread
    return 0.5 * (out + out.T)


class TooFew(NamedTuple):
    """That the units of a weighted fit are too few for its robust
    covariance: how many different ones there are, how many parameters were
    estimated, and how many of these the units' scores tell apart."""

    different: int
    parameters: int
    told: int

    def why(
        self,
        unit: str = "unit",
        errors: str = "with weights (w) the standard errors",
    ) -> str:
        """The reason, for the refusal of a standard error (#2500): of which
        ``errors``, and of what they are taken over."""
        k, n = self.parameters, self.different
        units = f"{n} different {unit}{'' if n == 1 else 's'}"
        of = f"{k} parameter{'' if k == 1 else 's'}"
        here = (
            f"{units} for {of}, where at least {k + 1} are needed (a unit "
            "that tells next to nothing of them is not counted)"
            if n <= k
            else f"{units}, which tell of {self.told} of the {of} only"
        )
        return (
            f"{errors} come from how the {unit}s "
            f"differ from each other, and there are too few: {here}"
        )


#: What to do about it. (The bootstrap is no way out: it draws the same few
#: units again, and gives bounds that are far too narrow, or of no width.)
ENOUGH_UNITS = (
    "Fit more units that differ, or if every weight is the same, fit without "
    "w: the weights then change no estimate. The bootstrap is no way out, as "
    "it only draws the same few units again."
)

#: How small, in standard errors, what the units tell of a parameter is
#: rounding: at the least and at the most. Between them it is this many times
#: how far the fit is from where the scores add up to 0.
_NOTHING_TOLD, _MOST_NOTHING, _TIMES_THE_FIT = 1e-6, 1e-3, 20.0


def units_too_few(
    bread: npt.NDArray,
    scores: npt.NDArray,
    n: npt.ArrayLike,
    w: npt.ArrayLike,
    rows: npt.NDArray,
) -> "TooFew | None":
    """Whether the units of a weighted fit are too few for the
    :func:`sandwich` of the same ``bread``, ``scores``, ``n`` and ``w`` to be
    a covariance; ``None`` where they are enough. ``rows`` says what each row
    is, a line of numbers for each: two of the same line are one unit seen
    twice.

    At the estimates the weighted scores add up to 0. So the scores of ``G``
    different units have a rank of ``G - 1`` at most, and with no more than
    as many units as parameters the sandwich is singular: it has standard
    errors of 0, or by rounding a negative variance, as chance has it
    (#2500). That is decided by the count. The rank can be less than that
    too, as where one unit alone tells of a coefficient, and is then found
    from the scores, each in units of the standard errors of the weighted
    information. A row with a score of 0, a unit that says nothing, does not
    count.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.weights import units_too_few
    >>> scores = np.array([[1.0, 0.5], [-1.0, -0.5], [1.0, 0.5]])
    >>> ages, one = np.array([[3.0], [5.0], [3.0]]), np.ones(3)
    >>> units_too_few(np.eye(2), scores, one, one * [0.5, 1, 0.5], ages)
    TooFew(different=2, parameters=2, told=1)
    """
    free = np.any(bread != 0, axis=0)
    k = int(free.sum())
    if k == 0:
        return None
    rows = np.asarray(rows, dtype=float)
    different = _how_many(rows, k)
    if different <= k:
        # (what they say can lower the count, and changes no answer)
        rank = max(different - 1, 0)
    else:
        rank = k
    n, w = np.asarray(n, dtype=float), np.asarray(w, dtype=float)
    turned = _in_standard_errors(np.asarray(bread, dtype=float), scores, free)
    if turned is not None:
        in_se = turned[0]
        each = in_se * (np.sqrt(n) * w)[:, None]
        length = np.sqrt(np.sum(each**2, axis=1))
        says = length > 1e-9 * np.max(length, initial=0.0)
        # (where none says anything, as units of one age and one parameter)
        different = max(_how_many(rows[says], k), 1)
        nothing = _nothing((n * w) @ in_se)
        told = np.linalg.svd(each, compute_uv=False)
        rank = min(rank, int(np.sum(told > nothing)), different - 1)
    return None if rank >= k else TooFew(different, k, rank)


def _in_standard_errors(
    bread: npt.NDArray, scores: npt.NDArray, free: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The scores in the ``free`` parameters, turned to have the weighted
    information as their unit, and what turned them; None where it is not
    positive definite, or by rounding not usable."""
    own = bread[np.ix_(free, free)]
    if not (np.all(np.isfinite(own)) and np.all(np.diag(own) > 0)):
        return None
    try:
        # (its scale first: the parameters' units differ by powers of ten)
        size = np.sqrt(np.diag(own))
        root = size[:, None] * np.linalg.cholesky(own / size[:, None] / size)
    except np.linalg.LinAlgError:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(scores, dtype=float)[:, free] @ root
    return (out, root) if np.all(np.abs(out) < 1e100) else None


def _nothing(total: npt.NDArray) -> float:
    """How little of a standard error is nothing told, for scores that add
    up to ``total`` at the estimates."""
    off = float(np.max(np.abs(total), initial=0.0))
    return min(max(_NOTHING_TOLD, _TIMES_THE_FIT * off), _MOST_NOTHING)


#: The share of its standard error that a parameter must have in a direction
#: of which nothing is told, to be one of those named.
_NAMED = 1e-3


def parameters_untold(
    bread: npt.NDArray,
    scores: npt.NDArray,
    n: npt.ArrayLike,
    w: npt.ArrayLike,
    back: npt.NDArray | None = None,
) -> npt.NDArray:
    """Which parameters have no standard error of their own in the
    :func:`sandwich` although the units are enough (``units_too_few``): a
    truth for each. ``back`` is the derivative of the parameters reported in
    those of ``bread``, where they are others (a fit about the covariates'
    centre).

    A direction in which every score is 0 is one that no unit tells of. A
    parameter that moves in it has a part of its spread missing; the others
    have all of theirs.

    Examples
    --------
    One unit alone in a group: its score in the group's coefficient is 0 at
    the estimates.

    >>> import numpy as np
    >>> from surpyval.utils.weights import parameters_untold
    >>> scores = np.array([[1.0, 0.0], [-2.0, 0.0], [1.0, 0.0]])
    >>> parameters_untold(np.eye(2), scores, np.ones(3), np.ones(3))
    array([False,  True])
    """
    bread = np.asarray(bread, dtype=float)
    out = np.zeros(len(bread), dtype=bool)
    free = np.any(bread != 0, axis=0)
    turned = _in_standard_errors(bread, scores, free)
    if turned is None or not free.any():
        return out
    in_se, root = turned
    n, w = np.asarray(n, dtype=float), np.asarray(w, dtype=float)
    each = in_se * (np.sqrt(n) * w)[:, None]
    _, told, ways = np.linalg.svd(each, full_matrices=len(each) < len(root))
    told = np.append(told, np.zeros(len(ways) - len(told)))
    ways = ways[told <= _nothing((n * w) @ in_se)]
    moves = np.zeros((len(out), len(ways)))
    moves[free] = root @ ways.T
    errors = bread
    if back is not None:
        moves, errors = back @ moves, back @ bread @ back.T
    size = np.sqrt(np.diag(errors))
    return np.any(np.abs(moves) > _NAMED * size[:, None], axis=1)


def _how_many(rows: npt.NDArray, k: int) -> int:
    """How many of ``rows`` are different: of many only the first are looked
    at, if they are enough for ``k`` parameters."""
    first = 50 * (k + 1)
    seen = len(np.unique(rows[:first], axis=0)) if len(rows) else 0
    if seen > k or len(rows) <= first:
        return seen
    return len(np.unique(rows, axis=0))


def what_rows_are(data: Any, *more: npt.ArrayLike) -> npt.NDArray:
    """What each row of a ``SurpyvalData`` is, for :func:`units_too_few`: its
    age or range, what was seen there, its window, and ``more`` (its
    covariates)."""
    size = len(data.n)
    parts = (data.x, data.c, data.t, *more)
    return np.hstack(
        [np.asarray(v, dtype=float).reshape(size, -1) for v in parts]
    )
