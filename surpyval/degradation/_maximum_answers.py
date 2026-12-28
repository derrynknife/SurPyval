"""What ``maximum_exists`` and ``maximum_check`` ask of the degradation models
(the lines of ``surpyval.utils.maximum_check.PROOFS`` that name them). The
arguments are in ``_process_proof``, ``_zero_proof``, ``_destructive_proof``
and ``_path_proof``."""

from dataclasses import replace
from typing import Any

from surpyval.utils.maximum_check import MaximumCheck

#: What the short reasons of the proofs mean, for a model fitted all the same.
_REASONS = {
    "noise-free": "the readings are noise-free: every increment is "
    "proportional to its time step",
    "noise-free above 0": "every increment above 0 is proportional to its "
    "time step, and those of 0 are what that rate gives below the resolution",
    "zero": "the increments above 0 are proportional to their time steps, but "
    "an increment of 0 lasted too long for that rate, and holds the fit",
    "still": "nothing moved at some stress, whose clock slows to a stop",
    "law": "every exact measurement lies on one path",
    "one time": "every unit was measured at the same time, so a whole line of "
    "paths is best, each as good as the others",
    "path": "the censored measurements let the path run off",
    "turn": "every exact measurement was made at one time, and the others let "
    "the path turn about its value there",
    "below": "every measurement at the first or the last time is known only "
    "to be below a level, and the best path is at 0 there or below",
    "flat": "the censored measurements do not rise with their levels",
    "level": "every measurement is censored, and for each scale some path is "
    "best, each as good as the others",
}


#: The page of the proofs, and the words of an answer with its theorem.
_PAGE = "proofs/degradation_joint"


def _in_words(
    answer: "tuple[bool | None, str]", theorem: str, else_why: str
) -> "tuple[bool | None, str, str]":
    found, why = answer
    named = "" if found is None else f"{_PAGE}: Theorem {theorem}"
    return found, _REASONS.get(why, why) or else_why, named


def _is_gamma(model: Any) -> bool:
    return type(model).__name__ == "GammaProcessModel"


def process_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of a gamma or Wiener process."""
    return _in_words(
        model._maximum_exists(),
        "1" if _is_gamma(model) else "8",
        "the readings are noise-free on no clock, and no stress's clock can "
        "slow to a stop",
    )


def process_theorem(model: Any) -> str:
    """What a proof of a gamma or Wiener fit rests on."""
    from .process_models import _increments

    stressed = model.gamma is not None
    if not _is_gamma(model):
        by = "Theorem 10" if stressed else "Theorem 9"
    elif stressed:
        by = "Theorems 5 and 6"
    else:
        # (the least of the increments is 0 where one of them is)
        _, given = model._fit_call
        dy = _increments(given["x"], given["y"], given["i"])[1]
        by = "Theorem 7" if min(dy) == 0 else "Theorem 4"
    return f"{_PAGE}: {by}"


def process_check(model: Any) -> MaximumCheck:
    """Of a gamma or Wiener process."""
    answer = model._maximum_check()
    if answer.status != "proven":
        return answer
    return replace(answer, theorem=process_theorem(model))


def destructive_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of a destructive degradation model."""
    alpha = model.distribution.name in ("Weibull", "LogLogistic")
    # (at one time the path is that of one sample)
    several = model.data is not None and len(set(model.data["x"])) > 1
    return _in_words(
        model._maximum_exists(),
        "26" if alpha and several else "12" if alpha else "11",
        "the measurements were made at two times or more, lie on no one path "
        "and let none run off",
    )


def destructive_theorem(model: Any) -> str:
    """What the proof of a destructive degradation fit rests on."""
    return "Proofs That a Fit Has a Solution: Theorems 5 and 6"


def population_exists(model: Any) -> "tuple[bool | None, str, str]":
    """Of the population of paths of a ``DegradationModel`` fitted with
    ``population_method="reml"``."""
    from ._path_proof import population_exists as of_paths

    return _in_words(
        of_paths(model), "17", "some unit's readings lie off its own best path"
    )
