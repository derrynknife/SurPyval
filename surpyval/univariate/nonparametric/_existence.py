"""Whether a non-parametric likelihood has a best answer, and which theorem
of ``docs/proofs/nonparametric.rst`` says so, for ``model.maximum_exists``
and ``model.maximum_check()`` (``utils.maximum_check.PROOFS``).

Each function takes a fitted model and reads what the fit kept. They are asked
of a model fitted by its likelihood alone: a Nelson-Aalen or Fleming-Harrington
curve maximises none. The theorems hold for any counts or weights above 0, and
the verdicts are from the data, not from where a search stopped."""

from dataclasses import replace
from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.weights import as_weighted

from ._other_bests import MOST_ASKED
from ._turnbull_npmle import DOES_NOT_EXIST, EXISTS, NOT_UNIQUE, UNDETERMINED

_PAGE = "proofs/nonparametric"


def _named(*numbers: int) -> str:
    return "; ".join(f"{_PAGE}: Theorem {k}" for k in numbers)


def _truncated(model: Any) -> "tuple[bool, bool]":
    """Whether some unit of a ``Turnbull`` fit entered late, and whether
    some could not have been seen beyond a time."""
    t = model.data["t"]
    return bool((t[:, 0] > -np.inf).any()), bool((t[:, 1] < np.inf).any())


def _verdict(model: Any) -> "str | None":
    """``npmle_existence``'s of a ``Turnbull`` fit. A dictionary does not keep
    it: of a restored model it is what the fit reached, or what was saved of
    whether there is a maximum (``True`` for both of those that have one)."""
    npmle = getattr(model, "npmle", None)
    if npmle == UNDETERMINED and getattr(model, "_npmle_exists", None):
        # (what is not settled is whether there are others)
        return EXISTS
    if npmle is not None:
        return str(npmle)
    if model.maximum in ("verified", "no finite maximum"):
        exists = model.maximum == "verified"
    else:
        saved = getattr(model, "_saved_existence", None)
        if saved is None or saved[0] is None:
            return None
        exists = bool(saved[0])
    return EXISTS if exists else DOES_NOT_EXIST


def curve_exists(model: Any) -> Existence:
    """Of a ``NonParametric`` curve that maximises a likelihood."""
    if model.model != "Turnbull":
        if model.maximum == "no finite maximum":
            return Existence(
                False,
                "every unit being watched failed at some time before others "
                "entered, whose chance of having been seen would be 0",
                _named(6),
            )
        return Existence(
            True, "the curve is above 0 at every entry", _named(6)
        )
    late, soon = _truncated(model)
    if not (late or soon):
        by = _named(1)
    elif not (late and soon):
        by = _named(10)
    elif not np.any(model.data["c"]):
        by = _named(11)
    else:
        # (what is left when the rows that decide nothing are left out)
        by = _named(9, 10, 11, 12, 27, 28)
    npmle = _verdict(model)
    if npmle == EXISTS:
        return Existence(
            True, "no unit's window can lose all its probability", by
        )
    if npmle == NOT_UNIQUE:
        return Existence(True, "though not the only one", by)
    if npmle == DOES_NOT_EXIST:
        goes = (
            "survival at some units' entry goes to 0"
            if not soon
            else (
                "chance of failing before some units' limit goes to 0"
                if not late
                else "probability of some units' windows goes to 0"
            )
        )
        return Existence(
            False,
            f"the likelihood keeps rising as the {goes}, where they could "
            "not have been seen at all",
            by,
        )
    return Existence(
        None,
        "units truncated on both sides, some of them censored: no condition "
        "that decides it for all such data is known",
    )


def of_other_curves(model: Any) -> str:
    """What is known of other curves as likely as a ``Turnbull`` fit that is
    proven to be a best one, for ``maximum_check()``."""
    from .turnbull import only_best

    if model.model != "Turnbull" or "x" not in (model.data or {}):
        return ""
    only, looked = only_best(model.data, model.x, model.R, MOST_ASKED)
    by = " (by Theorem 43, which Lean has not checked)" if looked else ""
    return {
        True: "no other is as likely, but for where in an interval the "
        f"failures lie{by}",
        False: f"it is not the only one{by}",
        None: "whether another curve is as likely is not known",
    }[only]


def curve_check(model: Any) -> MaximumCheck:
    """The slower proof for a ``Turnbull`` curve: of censored units with
    windows closed on both sides, for a few different windows."""
    if model.model != "Turnbull" or model.maximum == "no finite maximum":
        return MaximumCheck.not_known("the fit's own proof is all there is")
    from . import _window_ceiling
    from ._npmle_proof import search
    from .turnbull import fitted_masses

    if not any(_truncated(model)):
        return MaximumCheck.not_known("the search stopped short")
    rows = fitted_masses(model.data, model.x, model.R)
    if rows is None:
        return MaximumCheck.not_known(
            "the curve is that of the other units, and gives no chance to a "
            "range in which some units are known to have failed"
        )
    found = search(*rows)
    if found.better is not None:
        # (that curve may be one that gives a row left out no chance)
        every = fitted_masses(model.data, model.x, model.R, every=True)
        found = found if every is None else search(*every)
    # (searched with weights of mean 1, and said of those given)
    unit = as_weighted(1.0, model.data["n"], model.data.get("w"))
    by = _named(12, 14, 15, 29, 30, 31)
    if found.better is not None:
        curve = 1.0 - np.cumsum(found.better)[: len(model.x)]
        answer = MaximumCheck.beaten(
            np.clip(curve, 0.0, 1.0),
            found.by * unit,
            (
                "the fit stopped short of its peak (try a smaller tol and a "
                "larger max_iter)"
                if found.short
                else "the likelihood has another peak, higher than the fit's"
            )
            + ": params is the survival at model.x of the better curve",
            exists=True if found.exists else None,
        )
        # (that it is better is seen by working out the two likelihoods)
        return replace(answer, exists_theorem=by if found.exists else None)
    if found.gap is not None and found.gap <= PROVEN_WITHIN:
        answer = MaximumCheck.proven(
            found.gap * unit,
            f"{found.boxes} boxes of the windows' probabilities have a "
            "ceiling no higher",
            exists=True if found.exists else None,
        )
        return replace(answer, theorem=by)
    return MaximumCheck.not_known(
        {
            "windows": f"the units have {found.windows} different observation "
            f"windows, and more than {_window_ceiling.MOST_WINDOWS} are not "
            "tried: with fewer "
            "(entry and end times on a coarser grid) it can be told",
            "size": "the sample has too many different intervals for the "
            "search: ages on a coarser grid make them fewer",
            "limit": "the search reached its limit of work before the "
            "ceilings came down to the fit: ages on a coarser grid, or fewer "
            "different windows, make it quicker",
            "empty": "the search could not rule out curves that give one of "
            "the observation windows next to no probability",
        }.get(found.stopped, "the fit is not at the maximum, by its proof")
    )


def curve_theorem(model: Any) -> str:
    """The theorem behind a proven ``NonParametric`` curve."""
    if model.model != "Turnbull":
        return _named(6)
    late, soon = _truncated(model)
    if not (late or soon):
        return _named(3)
    return _named(14) if not (late and soon) else _named(12, 14, 15)


def incidence_exists(model: Any) -> Existence:
    """Of ``CompetingRisks``, by formula or by search."""
    if model.estimator == "NPMLE":
        return Existence(
            True, "the masses are a closed and bounded set", _named(1)
        )
    if model.maximum == "no finite maximum":
        return Existence(
            False,
            "every unit at risk failed at some time before others entered, "
            "whose chance of having been seen would be 0",
            _named(7),
        )
    if model.maximum == "verified":
        return Existence(
            True, "the event-free curve is above 0 at every entry", _named(7)
        )
    return Existence(None, "what the fit reached was not kept")


def incidence_theorem(model: Any) -> str:
    """The theorem behind a proven ``CompetingRisks``."""
    return _named(3 if model.estimator == "NPMLE" else 7)


_ALWAYS = "there is one on any data that the model takes"


def states_exist(model: Any) -> Existence:
    """Of ``MultiState``."""
    return Existence(True, _ALWAYS, _named(8))


def states_theorem(model: Any) -> str:
    """The theorem behind ``MultiState``."""
    return _named(8)


def pair_exists(model: Any) -> Existence:
    """Of ``BivariateTurnbull``."""
    return Existence(True, _ALWAYS, _named(1))


def pair_theorem(model: Any) -> str:
    """The theorem behind a proven ``BivariateTurnbull``."""
    return _named(3)


def panel_mean_exists(model: Any) -> Existence:
    """Of ``PanelCountMCF``."""
    return Existence(True, _ALWAYS, _named(18))


def panel_mean_theorem(model: Any) -> str:
    """The theorem behind a proven ``PanelCountMCF``."""
    return _named(19)


def panel_regression_exists(model: Any) -> Existence:
    """Of ``PanelCountRegression``."""
    from surpyval.recurrent._panel_proof import no_best_answer

    if model.maximum == "verified":
        return Existence(
            True, "the likelihood falls in every direction", _named(25)
        )
    if model.maximum != "no finite maximum":
        return Existence(None, "neither is proven")
    if no_best_answer(model._panel):
        return Existence(
            False,
            "a combination of the covariates puts every unit that had counted "
            "an event at or above all those inspected with it or later, and "
            "some unit without events below",
            _named(22),
        )
    return Existence(
        None,
        "the coefficients can run off at no cost: there is no single best "
        "answer, and there may be none",
    )


def panel_regression_theorem(model: Any) -> str:
    """The theorem behind a proven ``PanelCountRegression``."""
    return _named(25)
