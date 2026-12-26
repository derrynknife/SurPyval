"""Whether a non-parametric likelihood has a best answer, and which theorem
of ``docs/proofs/nonparametric.rst`` says so, for ``model.maximum_exists``
and ``model.maximum_check()`` (``utils.maximum_check.PROOFS``).

Each function takes a fitted model and reads what the fit kept."""

from typing import Any

from ._turnbull_npmle import DOES_NOT_EXIST, EXISTS, NOT_UNIQUE

_PAGE = "proofs/nonparametric"

#: The answer of a function of ``exists``: whether, and why.
Answer = tuple["bool | None", str]


def _named(*numbers: int) -> str:
    return "; ".join(f"{_PAGE}: Theorem {k}" for k in numbers)


def curve_exists(model: Any) -> Answer:
    """Of a ``NonParametric`` curve that maximises a likelihood."""
    if model.maximum == "no finite maximum":
        return False, (
            "the likelihood keeps rising as the survival at some units' entry "
            "goes to 0, where they could not have been seen at all"
        )
    npmle = getattr(model, "npmle", None)
    if npmle == EXISTS:
        return True, "no unit's window can lose all its probability"
    if npmle == NOT_UNIQUE:
        return True, "though not the only one"
    if npmle == DOES_NOT_EXIST:  # pragma: no cover - its maximum says so
        return False, "some units' windows lose all their probability"
    return None, (
        "units truncated on both sides, some of them censored: no condition "
        "that decides it for all such data is known"
    )


def curve_theorem(model: Any) -> str:
    """The theorem behind a proven ``NonParametric`` curve."""
    if model.model != "Turnbull":
        return _named(6)
    t = model.data["t"]
    late, soon = (t[:, 0] > -float("inf")).any(), (
        t[:, 1] < float("inf")
    ).any()
    if not (late or soon):
        return _named(3)
    return _named(14) if not (late and soon) else _named(12, 14, 15)


def incidence_exists(model: Any) -> Answer:
    """Of ``CompetingRisks``, by formula or by search."""
    if model.estimator == "NPMLE":
        return True, "the masses are a closed and bounded set"
    if model.maximum == "no finite maximum":
        return False, (
            "every unit at risk failed at some time before others entered, "
            "whose chance of having been seen would be 0"
        )
    return None, "what the fit reached was not kept"


def incidence_theorem(model: Any) -> str:
    """The theorem behind a proven ``CompetingRisks``."""
    return _named(3 if model.estimator == "NPMLE" else 7)


def always(model: Any) -> Answer:
    """Of the models with a best answer on any data that they take."""
    return True, "there is one on any data that the model takes"


def states_theorem(model: Any) -> str:
    """The theorem behind ``MultiState``."""
    return _named(8)


def pair_theorem(model: Any) -> str:
    """The theorem behind a proven ``BivariateTurnbull``."""
    return _named(3)


def panel_mean_theorem(model: Any) -> str:
    """The theorem behind a proven ``PanelCountMCF``."""
    return _named(19)


def panel_regression_exists(model: Any) -> Answer:
    """Of ``PanelCountRegression``."""
    if model.maximum == "no finite maximum":
        return False, (
            "a combination of the covariates puts every unit that had counted "
            "an event at or above all those inspected with it or later"
        )
    return None, "neither is proven"


def panel_regression_theorem(model: Any) -> str:
    """The theorem behind a proven ``PanelCountRegression``."""
    return _named(25)
