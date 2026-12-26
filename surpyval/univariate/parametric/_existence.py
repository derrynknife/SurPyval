"""Whether a one-sample likelihood has a highest value, asked of a fitted
model (``model.maximum_exists``).

The proofs are those that a fit is refused by, before its search:
``_maximum_exists`` for data without windows and
``fitters._truncated_maximum`` for data with them. Each says that there is a
maximum, that there is none, or which simpler law a member has to be more
likely than. A fitted member that is more likely than that law proves that
there is a maximum, though not that it is the highest member.
"""

from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence

from ._bootstrap import _fixed
from ._maximum_exists import Answer, read_data
from ._start_stop import joined_rows
from .fitters._truncated_maximum import (
    best_limit,
    limits_bound,
    windows_decide,
    windows_prove_none,
)

_ROWS_SAY = "the data rule out every edge that the family could run to"
_BEATS = (
    "the fit is more likely than every simpler law that the family tends to"
)

#: Of data that a whole curve of parameters fits equally well: they are
#: refused, but not because there is no best value.
_LEVEL = "no single best answer"


def _said(refusal: str) -> Existence:
    if _LEVEL in refusal:
        return Existence(None, refusal)
    return Existence(False, refusal)


def one_sample_exists(model: Any) -> Existence:
    """Whether the likelihood that a ``Parametric`` was fitted by has a
    highest value, with the reason; not known of a family, an option or
    data that no proof covers.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._existence import (
    ...     one_sample_exists,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], c=[0, 0, 1, 0, 1])
    >>> model.maximum, one_sample_exists(model).exists
    ('not proven', True)
    """
    dist, fixed = model.dist, _fixed(model)
    offset, lfp, zi = bool(model.offset), bool(model.lfp), bool(model.zi)
    hr = float(model.hr)
    try:
        model._ensure_surv_data()
    except ValueError:
        return Existence(None, "the model does not have its data")
    data = model.surv_data
    joined = joined_rows(dist, data, offset)
    data = data if joined is None else joined
    if type(dist).__name__ == "Hypoexponential_" and dist.k > 3:
        # (the best with one stage fewer is not itself proven to be that)
        return Existence(None)
    answer = read_data(dist, data, offset, lfp, zi, fixed, hr)
    if answer is not None:
        return _read(answer, model)
    if offset or fixed:
        return Existence(None)
    if lfp or zi:
        # (True here only where the rows that neither share can explain
        # settle that there is a maximum)
        if windows_decide(dist, data, offset, lfp, zi, fixed) and hr == 1:
            return Existence(True, _ROWS_SAY)
        return Existence(None)
    answer = windows_prove_none(dist, data, hr)
    if answer is not None and answer.refusal is not None:
        return _said(answer.refusal)
    limit = best_limit(dist, data) if hr == 1 else None
    if limit is None or not limits_bound(dist, data):
        return Existence(None)
    if limit.passed or limit.log_likelihood == -np.inf:
        return Existence(True, _ROWS_SAY)
    if not model.weighted and limit.beaten_by(-float(model.neg_ll())):
        return Existence(True, _BEATS)
    return Existence(None)


def _read(answer: Answer, model: Any) -> Existence:
    """``answer`` with the fit's own log-likelihood where it asks for it."""
    if answer.refusal is not None:
        return _said(answer.refusal)
    if answer.limit is None:
        return Existence(True, _ROWS_SAY)
    # (the law is as likely as the scaled weights make it, and a weighted
    # model's neg_ll has them as given)
    beaten = answer.limit.beaten_by(-float(model.neg_ll()))
    if beaten and not answer.limit.proven:
        return Existence(
            None,
            f"the family can run to {answer.limit.what}, and that is not "
            "proven to be the best law of its kind",
        )
    if beaten and not model.weighted:
        return Existence(True, _BEATS)
    return Existence(None, f"the family can run to {answer.limit.what}")
