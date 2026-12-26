"""What ``maximum_exists`` and ``maximum_check()`` say of the recurrent event
models whose fits are proven by a cover of all their parameters: the functions
that the table ``surpyval.utils.maximum_check.PROOFS`` names. The arguments are
in the modules that they call."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from surpyval.recurrent._stage_proof import prove_configurations
from surpyval.recurrent.parametric._change_point_proof import (
    no_best_change,
    prove_change,
)
from surpyval.recurrent.parametric._growth_proof import (
    best_answer,
    is_judged,
    prove_closest,
    prove_shape,
)
from surpyval.recurrent.parametric._inflection_cover import (
    best_inflection_exists,
    is_inflection,
    no_best_inflection,
    prove_closest_inflection,
    prove_inflection,
)
from surpyval.recurrent.parametric._rising_change_proof import rises_first
from surpyval.recurrent.parametric.software_growth import starts_early
from surpyval.recurrent.software._gap_cover import (
    CELLS,
    no_best_gaps,
    prove_gaps,
)
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.model_data import event_data
from surpyval.utils.own_law import known_class

#: Where the theorems named here are written out.
_PAGE = "proofs/growth"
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
    if is_inflection(dist):
        if no_best_inflection(dist, data, _QUICK):
            return (
                False,
                "a limit is more likely than any curve of the model",
                f"{_PAGE}: Theorem 12",
            )
        if best_inflection_exists(dist, data, model.params, 5 * _QUICK):
            return (
                True,
                "a curve is more likely than every limit",
                f"{_PAGE}: Theorem 9",
            )
        return None
    if _change_of(dist) is not None:
        return _change_exists(model, data)
    answer = best_answer(dist, data)
    early = answer.exists is None and is_judged(dist, data)
    if early and starts_early(dist, data):
        return (
            True,
            "the events come earlier, on average, than the model's limit "
            "would have them, though by next to nothing",
            f"{_PAGE}: Theorem 5",
        )
    by = "" if answer.exists is None else f"{_PAGE}: Theorem 5"
    return answer.exists, answer.reason, by


def _change_exists(model: Any, data: Any) -> Any:
    """:func:`intensity_exists` of a ``ChangePoint``: ``True`` where one is
    proven to be the best of all."""
    base, times = model.dist.base, _times_of(model)
    if times is None:
        return None
    if no_best_change(base, data, **times):
        return (
            False,
            "a constant rate that changes is more likely than any curve "
            "of the model",
            f"{_PAGE}: Theorem"
            + (" 15b" if rises_first(base) else "s 8 and 15"),
        )
    if _change_check(model, data).status in ("proven", "beaten"):
        return (
            True,
            "a change is more likely than every limit",
            f"{_PAGE}: Theorem 15" + "b" * rises_first(base),
        )
    return None


def _times_of(model: Any) -> dict | None:
    """The times of the change that a ``ChangePoint`` fit chose from, as
    ``prove_change`` takes them: the ends of the stretches between failures,
    or the one that was given."""
    chosen = getattr(model, "change_point", None) or {}
    if not chosen.get("estimated"):
        tau = model.dist.tau
        return None if tau is None else {"tau": tau}
    if chosen.get("candidates") is None:
        return None
    ends = np.asarray(chosen["candidates"], dtype=float)
    return {"ends": ends.reshape(-1, 2)}


def _change_check(model: Any, data: Any) -> MaximumCheck:
    """:func:`intensity_check` of a ``ChangePoint``."""
    base, times = model.dist.base, _times_of(model)
    value = -float(model._neg_ll(np.asarray(model.params)))
    fit = (model.dist.tau, model.params)
    found = None
    if times is not None:
        found = prove_change(base, data, value, fit=fit, **times)
    if found is None:
        return MaximumCheck.not_known(
            "the proof is of GoelOkumoto, CoxLewis, YamadaDelayedS and "
            "RayleighDefects, and of one system's failures at known times"
        )
    gap, better = found
    named = "s 6, 13 and 14"
    if rises_first(base):
        named = " 15b" if "tau" in (times or {}) else "s 15a and 15b"
    if gap is not None:
        return replace(
            MaximumCheck.proven(gap, "a ceiling over every change"),
            theorem=f"{_PAGE}: Theorem{named}",
        )
    if better is None:
        return MaximumCheck.not_known(
            "a ceiling over every change could not be brought down to the fit"
        )
    tau, params = better
    other = type(model.dist)(base, tau=tau).create_negll_func(data)
    by = -float(other(params)) - value
    if not by > 0:
        return MaximumCheck.not_known("the two are the same to rounding")
    return MaximumCheck.beaten(
        params, by, f"a change at tau = {tau:.17g} that the proof came upon"
    )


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
    if _change_of(dist) is not None:
        return _change_check(model, data)
    if is_inflection(dist):
        found = prove_inflection(dist, data, model.params)
    else:
        found = prove_shape(dist, data, model.params)
    if found is None:
        return MaximumCheck.not_known(
            "the proof is of some models only, and not of right truncated data"
        )
    gap, better = found
    if gap is not None:
        return replace(
            MaximumCheck.proven(gap, "a ceiling over every curve"),
            theorem=theorem_of_fit(model),
        )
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
    if is_inflection(dist):
        some = {} if most is None else {"most": most}
        found = prove_closest_inflection(dist, data, model.params, **some)
    else:
        found = prove_closest(dist, data, model.params)
    if found is None:
        return MaximumCheck.not_known("the proof is of some models only")
    less, closer = found
    if less is not None:
        return replace(
            MaximumCheck.proven(less, "a ceiling over every curve"),
            theorem=f"{_PAGE}: Theorem 23",
        )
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
    runs = no_best_gaps(data)
    if runs is None:
        return None
    return (
        False,
        f"the likelihood keeps rising as {runs} runs off",
        f"{_PAGE}: Theorem 19",
    )


def theorem_of_fit(model: Any) -> str:
    """The theorems by which a ``"verified"`` fit of a process is the best;
    ``""`` where its proof is not of this module's kind.

    Examples
    --------
    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent._maximum_checks import theorem_of_fit
    >>> theorem_of_fit(GoelOkumoto.fit([1, 2, 3, 10]))
    'proofs/growth: Theorems 6 and 7'
    """
    from surpyval.utils.intensity_proof import prove_intensity

    dist, data = model.dist, event_data(model)
    params = getattr(model, "params", None)
    if data is None or params is None or hasattr(model, "coeffs"):
        return ""
    change = _change_of(dist)
    if change is not None:
        kind = known_class(change[0]).rstrip("_")
        if kind in ("GoelOkumoto", "CoxLewis"):
            return f"{_PAGE}: Theorems 6, 13 and 14"
        return ""
    if is_inflection(dist):
        return f"{_PAGE}: Theorems 10 and 11"
    with np.errstate(all="ignore"):
        if prove_intensity(dist, data, np.asarray(params)) is not None:
            return ""
    if not is_judged(dist, data):
        return ""
    return f"{_PAGE}: Theorems 6 and 7"


def theorem_of_stages(model: Any) -> str:
    """The same for a growth model of trials. A ``LloydLipow`` fit is proven by
    tangent planes at points about it, or on an edge by the one at the fit."""
    name = type(model._fitter).__name__.rstrip("_")
    if name == "LloydLipow":
        return (
            "Proofs That a Fit Has a Solution: Theorems 5 and 6; "
            f"{_PAGE}: Theorem 20"
        )
    return f"{_PAGE}: Theorem 22" if name == "CrowAMSAADiscrete" else ""


def theorem_of_gaps(model: Any) -> str:
    """The same for a Littlewood-Verrall model."""
    return f"{_PAGE}: Theorems 17 and 18"


def gaps_check(model: Any) -> MaximumCheck:
    """The proof for a Littlewood-Verrall model, with ten times the cells that
    its fit looked at."""
    data = getattr(model, "_data", None)
    if data is None:
        return MaximumCheck.not_known("the model has no data")
    gap, better = prove_gaps(data, np.exp(model._u), 10 * CELLS)
    if gap is not None:
        return replace(
            MaximumCheck.proven(gap, "a ceiling over every alpha and psi"),
            theorem=theorem_of_gaps(model),
        )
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
        return (
            True,
            "its parameters are a closed set",
            f"{_PAGE}: Theorem 20",
        )
    if name == "CrowAMSAADiscrete":
        return (
            True,
            "a failure comes after the first stage, one before the last",
            f"{_PAGE}: Theorem 21",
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
        return replace(
            MaximumCheck.proven(gap, "a ceiling over every lambda and beta"),
            theorem=f"{_PAGE}: Theorem 22",
        )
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
