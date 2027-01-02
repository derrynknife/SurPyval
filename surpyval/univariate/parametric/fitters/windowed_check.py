"""What a fitted model says of its best answer where the units were seen
through windows (``tl``, ``tr``): the lines of ``utils.maximum_check.PROOFS``
for them.

- :func:`exists_in_windows` is the quick answer to "is there one?", for what
  ``_existence.one_sample_exists`` does not know;
- :func:`check_in_windows` the slower proof that the fit is it
  (``windowed_proof.check_fit``), asked by ``model.maximum_check()``.

The proofs are written out in ``docs/proofs/truncated.rst``.
"""

from dataclasses import replace
from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.theorems import is_read
from surpyval.utils.weights import mean_weight

from ._truncated_maximum import (
    _FAMILIES,
    _ONE_ENTRY,
    Limit,
    Rows,
    _law_behind,
    _only_touch,
    at_own_end,
    best_limit,
    likelihood_at,
    limits_bound,
    one_entry_came,
    settled,
    spread_out_fits,
    truncated_rows,
    windows_prove_none,
)
from .offset_verdict import is_plain_offset
from .windowed_gompertz import above_its_limits, gompertz_has_maximum
from .windowed_proof import (
    at_most,
    check_fit,
    check_fit_with_zeros,
    has_maximum,
)

#: The page of the proofs, by its path under ``docs``
WINDOWS_PAGE = "proofs/truncated"

_ROWS_SAY = "the data rule out every edge that the family could run to"
_BEATS = "the fit is more likely than every law that the family tends to"
_ANY_SHARE = (
    "every unit has a tr, so every share that ever fails has the same "
    "likelihood, and the data cannot choose among them"
)


def theorem(name: str) -> str:
    """``name``, such as ``"Theorem 5"``, with its page, once somebody has
    read it (``utils.theorems.READ``); ``""`` until then, as what a model
    says of its fit names no other.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.windowed_check import (
    ...     theorem,
    ... )
    >>> theorem("Theorem 5"), theorem("Theorem 99")
    ('proofs/truncated: Theorem 5', '')
    """
    found = f"{WINDOWS_PAGE}: {name}"
    return found if is_read(found) else ""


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
        if not found.exists:
            return found
        # (that it cancels is a remark on the page and no theorem)
        return Existence(True, _ANY_SHARE)
    return _of_the_plain_fit(model, rows)


def _of_the_plain_fit(model: Any, rows: Rows) -> Existence:
    """:func:`exists_in_windows` for a fit without an option."""
    dist, data = model.dist, model.surv_data
    refused = windows_prove_none(dist, data)
    if refused is not None and refused.refusal is not None:
        return Existence(None)
    name = type(dist).__name__
    if name in ("Gamma_", "Beta_") and settled(rows):
        return Existence(True, _ROWS_SAY, theorem("Theorem 13"))
    if name == "Gompertz_":
        named = theorem("Theorem 16")
        known, why = gompertz_has_maximum(data)
        if known is not None:
            return Existence(known, _ROWS_SAY if known else why, named)
        if above_its_limits(data, model.params):
            return Existence(True, _BEATS, named)
    limit = best_limit(dist, data)
    if limit is None or not limits_bound(dist, data):
        return Existence(None)
    return against_the_limit(dist, data, limit, model.params)


def against_the_limit(
    dist: Any, data: Any, limit: Limit, params: Any
) -> Existence:
    """Whether a plain fit of a family of a place and a spread to truncated
    ``data``, with ``params``, shows that there is a highest likelihood, by
    its best ``limit`` (``best_limit``, where ``limits_bound``). Its own is
    worked out by ``likelihood_at``, which keeps its digits: far out, at a
    spread of 1e8, what the fit says of itself can be above a law that it is
    below."""
    rows = truncated_rows(dist, data)
    ends = "Theorems 5 and 9" if _own_ends(dist, rows) else "Theorem 5"
    if limit.log_likelihood == -np.inf:
        return Existence(True, _ROWS_SAY, theorem(ends))
    if limit.passed:
        return Existence(True, _ROWS_SAY, theorem("Theorem 7"))
    if _one_entry(dist, rows) == "late":
        return Existence(True, _ROWS_SAY, theorem("Theorem 7a"))
    if limit.beaten_by(likelihood_at(dist, data, params)):
        ends = "Theorems 2 and 9" if _own_ends(dist, rows) else "Theorem 2"
        return Existence(True, _BEATS, theorem(ends))
    return Existence(None)


def _one_entry(dist: Any, rows: "Rows | None") -> str:
    """What ``one_entry_came`` says for a family that it is proven for."""
    behind = _law_behind(dist)
    if rows is None or behind not in _ONE_ENTRY:
        return ""
    return one_entry_came(rows, _FAMILIES[behind][1])[0]


def _own_ends(dist: Any, rows: "Rows | None") -> bool:
    """Whether a GumbelLEV has a failure at the end of its own window."""
    if rows is None or not at_own_end(rows):
        return False
    return type(dist).__name__ == "GumbelLEV_"


def theorem_of_none(dist: Any, data: Any, hr: float = 1.0) -> str:
    """The theorem by which ``windows_prove_none`` refuses ``data``; ``""``
    where there is none."""
    rows, name = truncated_rows(dist, data), type(dist).__name__
    if rows is None:
        return ""
    others = {
        **dict.fromkeys(("Gamma_", "Beta_"), "Theorem 13"),
        "InverseGaussian_": "Theorem 14",
        "BirnbaumSaunders_": "Theorem 15",
        "Gompertz_": "Theorem 16",
    }
    if name in others:
        return theorem(others[name]) if hr == 1 else ""
    if settled(rows) is False:
        number = "3"
    elif _own_ends(dist, rows):
        number = "9"
    elif _only_touch(rows):
        number = "4"
    elif spread_out_fits(rows):
        number = "4a"
    elif _one_entry(dist, rows):
        number = "7a"
    else:
        number = "7"
    return theorem(f"Theorem {number if hr == 1 else '21'}")


#: The most work for a proof, in boxes times different rows: up to three
#: minutes
_WORK = 40_000_000
#: and that many times as much for the families whose proofs end within it on
#: larger samples: 1,500 units of a Beta, 7,000 of a BirnbaumSaunders. (A Beta
#: has 0.3 million of these a second, a Gamma and an InverseGaussian 1 to 1.3,
#: a BirnbaumSaunders 1.2 to 1.5.)
_TIMES = {"Beta_": 1.25, "BirnbaumSaunders_": 2.25}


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
    if type(dist).__name__ == "Weibull_" and is_plain_offset(model):
        # (``offset_verdict.check_offset`` is asked next, and says more)
        return MaximumCheck.not_known("")
    held = model.offset or model.hr != 1 or model._user_fixed_idx()
    if held or (model.lfp and not cancels) or (model.lfp and model.zi):
        return MaximumCheck.not_known(
            "a fit to truncated data with an offset, a known hazard ratio, a "
            "limited share or a fixed parameter has no slower proof"
        )
    with at_most(_WORK * _TIMES.get(type(dist).__name__, 1.0)):
        if model.zi:
            f0 = float(model.f0)
            found = check_fit_with_zeros(dist, data, model.params, f0)
        else:
            found = check_fit(dist, data, model.params)
    if found.gap is not None:
        why = "a ceiling over all the parameter values, a region at a time"
        if cancels:
            why += f"; {_ANY_SHARE}"
        named = "Theorem 12" if _law_behind(dist) else "Theorem 18"
        if model.zi:
            named = named.replace("Theorem", "Theorems") + " and 19"
        gap = found.gap * mean_weight(data.n, data.w)
        # (that a share cancels is a remark on the page and no theorem)
        answer = MaximumCheck.proven(gap, why)
        return answer if cancels else _named(answer, named)
    if found.higher is not None and not model.zi:
        by = _more_likely(model, found.higher)
        if by > 0:
            return MaximumCheck.beaten(found.higher, by, "met on the way")
    if _plain(model):
        known, why = has_maximum(dist, data)
        if known is False:
            number = "16" if type(dist).__name__ == "Gompertz_" else "12"
            return _named(MaximumCheck.none(why), f"Theorem {number}")
        if known:
            return MaximumCheck.exists(why)
    return MaximumCheck.not_known(f"the proof did not end: {found.why}")


def _named(answer: MaximumCheck, name: str) -> MaximumCheck:
    """``answer`` with the theorem of the page that it rests on."""
    return replace(answer, theorem=theorem(name))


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
