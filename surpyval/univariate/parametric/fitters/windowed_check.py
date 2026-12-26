"""What a fitted model says of its best answer where the units were seen
through windows (``tl``, ``tr``): the lines of ``utils.maximum_check.PROOFS``
for them.

- :func:`exists_in_windows` is the quick answer to "is there one?", for what
  ``_existence.one_sample_exists`` does not know;
- :func:`check_in_windows` the slower proof that the fit is it
  (``windowed_proof.check_fit``), asked by ``model.maximum_check()``.

The proofs are written out in ``docs/proofs/truncated.rst``.
"""

from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.weights import mean_weight

from ._truncated_maximum import (
    Rows,
    best_limit,
    limits_bound,
    settled,
    truncated_rows,
    windows_prove_none,
)
from .windowed_gompertz import above_its_limits, gompertz_has_maximum
from .windowed_proof import check_fit, check_fit_with_zeros, has_maximum

#: Whether a user's own fit that found no finite maximum on truncated data is
#: refused where a proof of some 0.05 s then shows that there is none
#: (:func:`shown_to_have_none`). Off until the proof has been read by somebody
#: who did not write it.
REFUSE_BY_PROOF = False

_ROWS_SAY = "the data rule out every edge that the family could run to"
_BEATS = "the fit is more likely than every law that the family tends to"
_ANY_SHARE = (
    "every unit has a tr, so every share that ever fails has the same "
    "likelihood, and the data cannot choose among them"
)


def share_cancels(dist: Any, data: Any) -> bool:
    """Whether a limited share cancels from the likelihood: every unit was
    seen through a window with an end, so it is in the data because it
    failed.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.windowed_check import (
    ...     share_cancels,
    ... )
    >>> share_cancels(Weibull, SurpyvalData([2, 5, 7], tr=9))
    True
    """
    counted = np.asarray(data._likelihood_counts(), dtype=float) > 0
    ends = np.asarray(data.tr, dtype=float)[counted]
    return bool(ends.size and np.all(ends < float(dist.support[1])))


def _windowed_rows(model: Any) -> "Rows | None":
    """The rows of the model's data, or ``None`` where it does not have them
    or none was seen through a window."""
    try:
        model._ensure_surv_data()
    except ValueError:
        return None
    data = getattr(model, "surv_data", None)
    return None if data is None else truncated_rows(model.dist, data)


def _plain(model: Any) -> bool:
    """Whether the fit has no option and holds no parameter."""
    others = model.offset or model.lfp or model.zi or model.hr != 1
    return not others and not model._user_fixed_idx()


def exists_in_windows(model: Any) -> Existence:
    """Whether the likelihood of a ``Parametric`` fitted to truncated data
    has a highest value, for a Gamma, a Beta and a Gompertz, and for every
    family of a place and a spread where a limited share cancels.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.windowed_check import (
    ...     exists_in_windows,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], tl=[0, 2, 2, 3, 5])
    >>> exists_in_windows(model).exists
    True
    """
    rows = _windowed_rows(model)
    if rows is None:
        return Existence(None)
    dist, data = model.dist, model.surv_data
    if not _plain(model):
        others = model.offset or model.zi or model.hr != 1
        if others or model._user_fixed_idx() or not share_cancels(dist, data):
            return Existence(None)
        # (the likelihood is that without a share)
        found = _of_the_plain_fit(model, rows)
        return found._replace(why=_ANY_SHARE) if found.exists else found
    return _of_the_plain_fit(model, rows)


def _of_the_plain_fit(model: Any, rows: Rows) -> Existence:
    """:func:`exists_in_windows` for a fit without an option."""
    dist, data = model.dist, model.surv_data
    refused = windows_prove_none(dist, data)
    if refused is not None and refused.refusal is not None:
        return Existence(None)
    name = type(dist).__name__
    if name in ("Gamma_", "Beta_") and settled(rows):
        return Existence(True, _ROWS_SAY)
    if name == "Gompertz_":
        known, why = gompertz_has_maximum(data)
        if known is not None:
            return Existence(known, _ROWS_SAY if known else why)
        if above_its_limits(data, model.params):
            return Existence(True, _BEATS)
    limit = best_limit(dist, data)
    if limit is not None and limits_bound(dist, data):
        if limit.passed or limit.log_likelihood == -np.inf:
            return Existence(True, _ROWS_SAY)
        value = -float(model.neg_ll()) / mean_weight(data.n, data.w)
        if limit.beaten_by(value):
            return Existence(True, _BEATS)
    return Existence(None)


def check_in_windows(model: Any) -> MaximumCheck:
    """The proof that a ``Parametric`` fitted to truncated data is at the
    highest point of its likelihood, or what is in its way.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.windowed_check import (
    ...     check_in_windows,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], tl=[0, 2, 2, 3, 5])
    >>> check = check_in_windows(model)
    >>> check.status, check.gap <= 1e-6
    ('proven', True)
    """
    if _windowed_rows(model) is None:
        return MaximumCheck.not_known("there is no slower proof for this fit")
    dist, data = model.dist, model.surv_data
    cancels = model.lfp and share_cancels(dist, data)
    held = model.offset or model.hr != 1 or model._user_fixed_idx()
    if held or (model.lfp and not cancels) or (model.lfp and model.zi):
        return MaximumCheck.not_known(
            "a fit to truncated data with an offset, a known hazard ratio, a "
            "limited share or a fixed parameter has no slower proof"
        )
    if model.zi:
        found = check_fit_with_zeros(dist, data, model.params, float(model.f0))
    else:
        found = check_fit(dist, data, model.params)
    if found.gap is not None:
        why = "a ceiling over all the parameter values, a region at a time"
        if cancels:
            why += f"; {_ANY_SHARE}"
        return MaximumCheck.proven(
            found.gap * mean_weight(data.n, data.w), why
        )
    if found.higher is not None and not model.zi:
        by = _more_likely(model, found.higher)
        if by > 0:
            return MaximumCheck.beaten(found.higher, by, "met on the way")
    if _plain(model):
        known, why = has_maximum(dist, data)
        if known is False:
            return MaximumCheck.none(why)
        if known:
            return MaximumCheck.exists(why)
    return MaximumCheck.not_known(f"the proof did not end: {found.why}")


def _more_likely(model: Any, params: Any) -> float:
    """How much more likely ``params`` are than the fit's."""
    data, dist = model.surv_data, model.dist
    with np.errstate(all="ignore"):
        own, other = (
            float(dist._neg_ll_func(data, *v, 0.0, 0.0, 1.0))
            for v in (model.params, params)
        )
    by = own - other
    return by if np.isfinite(by) else 0.0


def shown_to_have_none(dist: Any, data: Any) -> str:
    """Why no parameters are the best on truncated ``data``, where the slower
    proof shows it; ``""`` elsewhere. For a fit that has found no finite
    maximum: the simpler law it ran to is then the best there is."""
    known, why = has_maximum(dist, data)
    return why if known is False else ""
