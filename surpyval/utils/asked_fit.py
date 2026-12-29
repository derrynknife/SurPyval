"""Which fitter the user called. A fit often makes others on its way: a
regression starts from its baseline's own fit, a mixture from one for each
component. What a family does for the user alone is not done for these."""

import contextlib
import contextvars
from collections.abc import Iterator
from typing import Any

_ASKED: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "surpyval_asked_fit", default=None
)


@contextlib.contextmanager
def fit_asked_of(fitter: Any) -> Iterator[None]:
    """While a public ``fit`` of ``fitter`` runs: it is the one asked for,
    unless it is itself called by another."""
    if fitter is None or _ASKED.get() is not None:
        yield
        return
    token = _ASKED.set(fitter)
    try:
        yield
    finally:
        _ASKED.reset(token)


def is_asked_for(fitter: Any) -> bool:
    """Whether the fit under way was asked of ``fitter`` itself, and not of
    a model that fits it on its way.

    Examples
    --------
    >>> from surpyval import Uniform, Weibull
    >>> from surpyval.utils.asked_fit import fit_asked_of, is_asked_for
    >>> with fit_asked_of(Weibull):
    ...     is_asked_for(Weibull), is_asked_for(Uniform)
    (True, False)
    """
    asked = _ASKED.get()
    return asked is None or asked is fitter
