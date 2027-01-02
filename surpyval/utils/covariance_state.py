"""What is said with the covariance, or the standard errors, of a fit that is
not at a maximum of its likelihood.

The inverse of the observed information is the covariance of the estimates
where the fit is at a maximum. Elsewhere it can still be finite and look like
any other, so the state of the fit (``model.maximum``) is said with it, in the
same words for every model. The numbers are given as they are; the Wald
*bounds* of a fit with no finite maximum are not (``utils.wald_maximum``).
"""

import functools
import os
import sys
import threading
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from surpyval.utils import _value_method
from surpyval.utils.validation import bound_owner, not_a_caller
from surpyval.utils.warnings import caller_stacklevel

F = TypeVar("F", bound=Callable[..., Any])

#: The states of a fit that is not at a maximum, in words.
NOT_AT_A_MAXIMUM = {
    "no finite maximum": (
        "the likelihood has no finite maximum, and the parameters are "
        "where the search stopped"
    ),
    "unverified": (
        "the search did not reach a point shown to be a maximum of the "
        "likelihood"
    ),
}


def warn_not_at_a_maximum(name: str, maximum: Any, ways: str = "") -> None:
    """Warn that the covariance of the fit ``name`` is not to be read as
    usual, where its ``maximum`` is one of :data:`NOT_AT_A_MAXIMUM`;
    ``ways`` is the likelihood-ratio bound, as it is asked for, where the
    model has it.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.covariance_state import warn_not_at_a_maximum
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_not_at_a_maximum("Weibull", "verified")
    ...     warn_not_at_a_maximum("Weibull", "unverified")
    >>> len(caught)
    1
    """
    why = NOT_AT_A_MAXIMUM.get(maximum)
    if why is None:
        return
    instead = "report none"
    if ways:
        instead = (
            f"use the likelihood-ratio bounds ({ways}), which do not lean on "
            "it, or report none"
        )
    warnings.warn(
        f"This {name} fit is not at a maximum (model.maximum is {maximum!r}): "
        f"{why}. The covariance is the inverse of the curvature there, which "
        "is not the spread of the estimates, so its standard errors mean "
        f"little: {instead}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_TESTS = _PACKAGE + "tests" + os.sep


def _any_nan(values: Any) -> bool:
    return bool(np.isnan(np.asarray(values, dtype=float)).any())


class _Reading(threading.local):
    """The calls of ``standard_errors`` that are under way: each model, and
    the covariance that it has asked itself for."""

    def __init__(self) -> None:
        self.calls: list[list[Any]] = []


_READING = _Reading()


def says_its_state(method: F) -> F:
    """A decorator of a model's ``covariance`` or ``standard_errors``: called
    by the user, and not by the package's own code, it says so where the fit
    is not at a maximum (:func:`warn_not_at_a_maximum`). Not where a variance
    is ``nan``: the model has then marked what has none, or warned that there
    is none. A standard error that is ``nan`` as the root of a variance below
    0 is no such mark: it is said, as ``covariance`` says it. That is seen
    where ``standard_errors`` asks for its variances through
    ``self.covariance()``; one that works them out otherwise has to mark a
    variance below 0 itself."""

    @functools.wraps(method)
    def said(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls, reads = _READING.calls, method.__name__ == "standard_errors"
        if reads:
            calls.append([self, None])
        try:
            out = method(self, *args, **kwargs)
        finally:
            asked = calls.pop()[1] if reads else None
        if not reads and calls and calls[-1][0] is self:
            calls[-1][1] = out
        maximum = getattr(self, "maximum", None)
        if maximum not in NOT_AT_A_MAXIMUM:
            return out
        frame = sys._getframe(1)
        if frame.f_globals.get("__name__") == _value_method.__name__:
            # (called through ``value_method``: by whoever called that)
            frame = frame.f_back or frame
        caller = os.path.abspath(frame.f_code.co_filename)
        own = caller.startswith(_PACKAGE) and not caller.startswith(_TESTS)
        if own:
            return out
        # (a covariance without a nan has said nothing of a variance below 0)
        if _any_nan(out) and (asked is None or _any_nan(asked)):
            return out
        ways = getattr(self, "_ways_without_wald", lambda *_: "")
        warn_not_at_a_maximum(
            bound_owner(self), maximum, ways("param_cb", {"name": ""})
        )
        return out

    return not_a_caller(said)
