"""Whether a maximum-likelihood fit of a distribution has a best answer on
some data: ``True``, ``False`` with the reason, or ``None`` where that is not
known.

It is read from the data, before any search, by the tests that a fit makes
too (``_maximum_exists`` and, for windows, ``fitters._truncated_maximum``,
with their proofs). ``None`` is no verdict: the law is not one that the tests
are proven for, or the data leave it to the fit, which has to beat the simpler
law named in the reason. A fit that is ``"verified"`` answers it: its proof
shows that there is a maximum.

Of a ``CustomDistribution`` nothing is known but the function given, so the
answer is ``None`` whatever the data. (A user who knows more can say so:
``fitters.declared_concave``.)
"""

from __future__ import annotations

from typing import Any, NamedTuple

from ._maximum_exists import read_data
from .fitters._truncated_maximum import (
    _law_behind,
    settled,
    truncated_rows,
    windows_prove_none,
)


class BestAnswer(NamedTuple):
    """What :func:`has_best_answer` says."""

    exists: "bool | None"
    #: Why there is none, or why it is not known; ``""`` where there is one.
    why: str = ""


def has_best_answer(
    dist: Any,
    surv_data: Any,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: "dict[str, float] | None" = None,
) -> BestAnswer:
    """Whether the maximum-likelihood fit of ``dist`` to ``surv_data`` (a
    ``SurpyvalData`` inside its support), with these options, has a maximum.

    Examples
    --------
    >>> from surpyval import Geometric, NegativeBinomial, SurpyvalData
    >>> from surpyval.univariate.parametric._has_best_answer import (
    ...     has_best_answer,
    ... )
    >>> has_best_answer(NegativeBinomial, SurpyvalData([1, 2, 9, 30]))
    BestAnswer(exists=True, why='')
    >>> has_best_answer(NegativeBinomial, SurpyvalData([4, 5, 5, 6])).exists
    False
    >>> has_best_answer(Geometric, SurpyvalData([1, 1, 1]))
    BestAnswer(exists=True, why='')
    """
    plain = not (offset or lfp or zi or fixed)
    end = getattr(dist, "_mle_at_an_end", None)
    if plain and end is not None and end(surv_data) is not None:
        # (at the end of a parameter's range, where the family has a law)
        return BestAnswer(True)
    if type(dist).__name__ == "Hypoexponential_" and dist.k != 2:
        return BestAnswer(None, "no test is proven for other than two stages")
    answer = read_data(dist, surv_data, offset, lfp, zi, fixed)
    if answer is None and plain:
        answer = windows_prove_none(dist, surv_data)
        rows = truncated_rows(dist, surv_data) if answer is None else None
        if rows is not None and _law_behind(dist) and settled(rows):
            return BestAnswer(True)
    if answer is None:
        return BestAnswer(
            None,
            f"no test is proven for a {dist.name} on these data with these "
            "options",
        )
    if answer.refusal is not None:
        return BestAnswer(False, answer.refusal)
    if answer.limit is not None:
        return BestAnswer(
            None,
            "the data do not settle it: there is one if some "
            f"{dist.name} has a log-likelihood above "
            f"{answer.limit.log_likelihood:.7g}, that of {answer.limit.what}, "
            "which none of them reaches",
        )
    return BestAnswer(True)
