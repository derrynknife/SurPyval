"""Data of which it is not known whether the likelihood has a maximum, where
a part of them alone has none (one cause of failure taken by itself, say).

The whole can have a maximum all the same, so the search is made. Where it
ends at a peak that passes every check, that is the fit. Where it does not,
there is nothing to report as an estimate, and the data are refused, by the
error that such data always had (what tries another way after it goes on to do
so), in words that claim no proof that there is no maximum.
"""

import warnings
from collections.abc import Callable
from typing import Any

from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fitted_anyway,
)
from surpyval.utils.warnings import collecting_warnings


def searched(
    search: Callable[[], Any],
    state: Callable[[Any], str],
    doubts: dict[str, str],
    what: str,
    advice: str,
) -> Any:
    """What ``search()`` finds, if there are no ``doubts`` or its ``state`` is
    that of a maximum, or a fit is to be made anyway
    (``no_maximum.fit_anyway``); otherwise a ``NoFiniteMaximumError``.
    ``doubts`` says, by the name of each part of the data that alone has no
    best answer, what the data lack; ``what`` names the fit and ``advice``
    says what to do.

    Examples
    --------
    >>> from surpyval.utils.unsettled import searched
    >>> searched(lambda: "not proven", str, {"cause 'a'": "one age"}, "", "")
    'not proven'
    >>> searched(lambda: "unverified", str, {}, "", "")
    'unverified'
    """
    if not doubts or fitted_anyway():
        return search()
    with collecting_warnings() as said:
        found = search()
    if state(found) not in PASSED_CHECKS:
        lack = "; ".join(f"for {k}, {why}" for k, why in doubts.items())
        raise NoFiniteMaximumError(
            f"{what}: the search came to no maximum of the likelihood on "
            "this data, and whether there is one is not known. The data say "
            f"too little: {lack}. {advice}"
        )
    for w in said:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return found
