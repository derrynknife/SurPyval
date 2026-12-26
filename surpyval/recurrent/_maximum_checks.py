"""What ``maximum_exists`` and ``maximum_check()`` say of the recurrent event
models whose fits are proven by a cover of all their parameters: the functions
that the table ``surpyval.utils.maximum_check.PROOFS`` names. The arguments are
in the modules that they call."""

from __future__ import annotations

from typing import Any

import numpy as np

from surpyval.recurrent._stage_proof import prove_configurations
from surpyval.recurrent.parametric import _growth_proof as growth
from surpyval.recurrent.parametric import _inflection_cover as inflection
from surpyval.recurrent.parametric._change_point_proof import no_best_change
from surpyval.recurrent.software import _gap_cover as gap_cover
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.model_data import event_data

#: The most cells that a quick answer looks at.
_QUICK = 20_000


def intensity_exists(model: Any) -> Any:
    """Whether some curve of the process that ``model`` was fitted with is the
    most likely on its data.

    Examples
    --------
    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent._maximum_checks import intensity_exists
    >>> intensity_exists(GoelOkumoto.fit([1, 2, 3, 10]))[0]
    True
    """
    dist, data = model.dist, event_data(model)
    if data is None:
        return None
    if inflection.is_inflection(dist):
        if inflection.no_best_inflection(dist, data, _QUICK):
            return False, "a limit is more likely than any curve of the model"
        if inflection.best_inflection_exists(
            dist, data, model.params, 5 * _QUICK
        ):
            return True, "a curve is more likely than every limit"
        return None
    change = _change_of(dist)
    if change is not None:
        base, tau = change
        if tau is None:
            return None
        if no_best_change(base, data, tau=tau):
            return False, (
                "a constant rate that changes is more likely than any curve "
                "of the model"
            )
        return None
    answer = growth.best_answer(dist, data)
    return answer.exists, answer.reason


def _change_of(dist: Any) -> tuple[Any, float | None] | None:
    """The base model and ``tau`` of a ``ChangePoint``."""
    from surpyval.recurrent.parametric.clocks import ChangePoint

    return (dist.base, dist.tau) if type(dist) is ChangePoint else None


def intensity_check(model: Any) -> MaximumCheck:
    """The proof, by a cover of every curve, that ``model`` is the most likely
    on its data; or what is known in its place."""
    dist, data = model.dist, event_data(model)
    if data is None:
        return MaximumCheck.not_known("the model has no data")
    if inflection.is_inflection(dist):
        found = inflection.prove_inflection(dist, data, model.params)
    else:
        found = growth.prove_shape(dist, data, model.params)
    if found is None:
        return MaximumCheck.not_known(
            "the proof is of some models only, and not of right truncated data"
        )
    gap, better = found
    if gap is not None:
        return MaximumCheck.proven(gap, "a ceiling over every curve")
    if better is None:
        return MaximumCheck.not_known(
            "a ceiling over every curve could not be brought down to the fit"
        )
    by = float(model._neg_ll(np.asarray(model.params)) - model._neg_ll(better))
    if not by > 0:
        return MaximumCheck.not_known(
            "the likelihood has too few digits to tell the fit from a curve "
            "that the proof finds better"
        )
    return MaximumCheck.beaten(better, by, "a curve that the proof came upon")


def closest_exists(model: Any) -> Any:
    """Whether some curve is the closest to the MCF, of a least-squares fit:
    ``True`` where the fit is proven to be it."""
    check = _closest(model, 5 * _QUICK)
    return True if check.status == "proven" else None


def closest_check(model: Any) -> MaximumCheck:
    """The proof that a least-squares fit is the closest curve to the MCF."""
    return _closest(model, None)


def _closest(model: Any, most: int | None) -> MaximumCheck:
    dist, data = model.dist, event_data(model)
    if data is None:
        return MaximumCheck.not_known("the model has no data")
    if inflection.is_inflection(dist):
        some = {} if most is None else {"most": most}
        found = inflection.prove_closest_inflection(
            dist, data, model.params, **some
        )
    else:
        found = growth.prove_closest(dist, data, model.params)
    if found is None:
        return MaximumCheck.not_known("the proof is of some models only")
    less, closer = found
    if less is not None:
        return MaximumCheck.proven(less, "a ceiling over every curve")
    if closer is None:
        return MaximumCheck.not_known(
            "a ceiling over every curve could not be brought down to the fit"
        )
    q, r, d = data.to_xrd()
    mcf = np.cumsum(d / r)

    def error(params: Any) -> float:
        return float(np.sum((dist.cif(q, *params) - mcf) ** 2))

    by = error(model.params) - error(closer)
    if not by > 0:
        return MaximumCheck.not_known("the two are the same to rounding")
    return MaximumCheck.beaten(closer, by, "a curve that the proof came upon")


def gaps_exist(model: Any) -> Any:
    """Whether some Littlewood-Verrall model is the most likely on the gaps
    that ``model`` was fitted to."""
    data = getattr(model, "_data", None)
    if data is None:
        return None
    runs = gap_cover.no_best_gaps(data)
    if runs is None:
        return None
    return False, f"the likelihood keeps rising as {runs} runs off"


def gaps_check(model: Any) -> MaximumCheck:
    """The proof for a Littlewood-Verrall model, with ten times the cells that
    its fit looked at."""
    data = getattr(model, "_data", None)
    if data is None:
        return MaximumCheck.not_known("the model has no data")
    gap, better = gap_cover.prove_gaps(
        data, np.exp(model._u), 10 * gap_cover.CELLS
    )
    if gap is not None:
        return MaximumCheck.proven(gap, "a ceiling over every alpha and psi")
    if better is None:
        return MaximumCheck.not_known(
            "a ceiling over every alpha and psi could not be brought down to "
            "the fit"
        )
    by = data.log_likelihood(*better) - model.log_likelihood
    alpha, *ends = better
    params = np.array([alpha, *data.betas(*ends)])
    if not by > 0:
        return MaximumCheck.not_known("the two are the same to rounding")
    return MaximumCheck.beaten(params, by, "a model the proof came upon")


def stages_exist(model: Any) -> Any:
    """Whether a growth model of trials has a best fit. A ``LloydLipow`` has:
    its parameters are a closed triangle. So has a ``CrowAMSAADiscrete`` that
    was fitted: the data where it runs off are refused."""
    name = type(model._fitter).__name__.rstrip("_")
    if name == "LloydLipow":
        return True, "its parameters are a closed set"
    if name == "CrowAMSAADiscrete":
        return (
            True,
            "a failure comes after the first stage, one before the last",
        )
    return None


def stages_check(model: Any) -> MaximumCheck:
    """The proof for a ``CrowAMSAADiscrete``."""
    name = type(model._fitter).__name__.rstrip("_")
    data = getattr(model, "_d", None)
    if name != "CrowAMSAADiscrete" or data is None:
        return MaximumCheck.not_known("the proof is not of this model")
    gap, better = prove_configurations(
        data.failures, data.trials, model.params
    )
    if gap is not None:
        return MaximumCheck.proven(gap, "a ceiling over every lambda and beta")
    if better is None:
        return MaximumCheck.not_known(
            "a ceiling over every lambda and beta could not be brought down "
            "to the fit"
        )
    by = float(
        model._fitter._nll_params(model.params, data)
        - model._fitter._nll_params(better, data)
    )
    if not by > 0:
        return MaximumCheck.not_known("the two are the same to rounding")
    return MaximumCheck.beaten(better, by, "a model the proof came upon")
