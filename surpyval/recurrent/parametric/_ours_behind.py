"""What SurPyval's process behind one of the user's own says of a fit.

A process of the user's own that is built on one of SurPyval's, with a
cumulative intensity of its own (#2360), is not refused by a theorem on ours:
the proofs are about ours. But it can run off as ours does, and its fit is
then warned of, as that of a distribution of the user's own is
(``_fit_inputs.FitInputsMixin._warn_as_of_ours``).
"""

from __future__ import annotations

import warnings
from typing import Any

from surpyval.recurrent.parametric._no_best_fit import LIMIT_MARGIN
from surpyval.recurrent.parametric.counting_process import has_own_law
from surpyval.utils.no_maximum import (
    maximum_warnings_quiet,
    reason_of,
    warn_as_of_ours,
    warn_no_maximum,
)
from surpyval.utils.own_law import as_made, family_of
from surpyval.utils.warnings import caller_stacklevel


def process_behind(process: Any) -> Any:
    """SurPyval's process that ``process``, one of the user's own, is built
    on; ``None`` for one of SurPyval's, and where nothing is known of it."""
    if not has_own_law(process):
        return None
    family = family_of(process)
    made = None if family is None else as_made(family)
    return made if hasattr(made, "_limits_to_beat") else None


def level_with_ours(process: Any, data: Any, log_likelihood: float) -> bool:
    """Whether a search over ``process`` stopped level with a limit of the
    one of SurPyval's behind it, with a warning where it did."""
    ours = process_behind(process)
    if ours is None:
        return False
    limits = list(ours._limits_to_beat(data.split_for_nhpp_likelihood()))
    if hasattr(ours, "_limit_log_likelihoods"):
        limits += ours._limit_log_likelihoods(data)
    level = LIMIT_MARGIN * max(1.0, abs(log_likelihood))
    near = [v for v in limits if abs(v - log_likelihood) <= level]
    if not near:
        return False
    names = " and ".join(process.parameter_names)
    warn_no_maximum(
        f"the {process.name} likelihood is no higher anywhere the search "
        f"went (log-likelihood {log_likelihood:.7g}) than in a limit of "
        f"SurPyval's {ours.name} ({near[0]:.7g}), and the search stopped "
        "level with it",
        f"The reported {names} are only where the search stopped, and their "
        "standard errors and bounds mean nothing",
        f"whether {process.name} has a better answer elsewhere is not known: "
        "try another `init`, or fit HPP (a constant rate) or CrowAMSAA (a "
        "power law) and compare them with aic()",
    )
    return True


def warn_as_ours_would(process: Any, data: Any, how: str, params: Any) -> None:
    """Of a fit by ``process`` that says nothing itself: warn where the
    process of SurPyval's behind it would refuse the data, or (by least
    squares) would be no closer than its limit."""
    ours = process_behind(process)
    if ours is None or maximum_warnings_quiet():
        return
    try:
        ours._check_identified(data, how)
    except ValueError as refusal:
        known = f"the fit is refused: {reason_of(str(refusal))}"
        warn_as_of_ours(ours.name, known, process.name, "process")
        return
    if how == "MSE" and hasattr(ours, "_limit_moment"):
        from .software_growth import closer_than_limit

        if closer_than_limit(ours, data, params, process.cif) is not True:
            warnings.warn(
                f"The {process.name} curve is no closer to the mean "
                "cumulative function, to within rounding, than that of the "
                f"limit of SurPyval's {ours.name}, {ours._limit_name}. The "
                "parameters may be only where the search stopped: fit HPP (a "
                "constant rate) or CrowAMSAA (a power law) and compare the "
                "curves.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
