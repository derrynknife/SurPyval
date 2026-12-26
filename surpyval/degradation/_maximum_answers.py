"""What ``maximum_exists`` and ``maximum_check`` ask of the degradation models
(the lines of ``surpyval.utils.maximum_check.PROOFS`` that name them). The
arguments are in ``_process_proof``, ``_zero_proof``, ``_destructive_proof``
and ``_path_proof``."""

from typing import Any

from surpyval.utils.maximum_check import MaximumCheck

#: What the short reasons of the proofs mean, for a model fitted all the same.
_REASONS = {
    "noise-free": "the readings are noise-free: every increment is "
    "proportional to its time step",
    "zero": "the increments above 0 are proportional to their time steps, but "
    "an increment of 0 lasted too long for that rate, and holds the fit",
    "still": "nothing moved at some stress, whose clock slows to a stop",
    "law": "every exact measurement lies on one path",
    "one time": "every unit was measured at the same time, so a whole line of "
    "paths is best, each as good as the others",
    "path": "the censored measurements let the path run off",
    "flat": "the censored measurements do not rise with their levels",
    "level": "every measurement is censored, and for each scale some path is "
    "best, each as good as the others",
}


def _in_words(answer: "tuple[bool | None, str]") -> "tuple[bool | None, str]":
    found, why = answer
    return found, _REASONS.get(why, why)


def process_exists(model: Any) -> "tuple[bool | None, str]":
    """Of a gamma or Wiener process."""
    found, why = _in_words(model._maximum_exists())
    return found, why or (
        "the readings are noise-free on no clock, and no stress's clock can "
        "slow to a stop"
    )


def process_check(model: Any) -> MaximumCheck:
    """Of a gamma or Wiener process."""
    return model._maximum_check()


def destructive_exists(model: Any) -> "tuple[bool | None, str]":
    """Of a destructive degradation model."""
    found, why = _in_words(model._maximum_exists())
    return found, why or (
        "the measurements were made at two times or more, lie on no one path "
        "and let none run off"
    )


def population_exists(model: Any) -> "tuple[bool | None, str]":
    """Of the population of paths of a ``DegradationModel`` fitted with
    ``population_method="reml"``."""
    from ._path_proof import population_exists as of_paths

    found, why = of_paths(model)
    return found, why or "some unit's readings lie off its own best path"
