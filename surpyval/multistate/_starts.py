"""When the likelihood of a panel fit is searched from further starts.

With states that can be recorded wrongly, or a distribution with a shape for
each move, it can have several peaks. A first search that ends at a peak
inside every range is seldom beaten by another (3 of 230 random samples), and
one that leaves a doubt often is (1 in 6 to 1 in 3): it ends at no peak, or
with a rate or a probability at a limit. So a fit goes on from further starts
only where the first left a doubt; ``maximum_check()`` does it for the others
(:func:`every_start`).
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator

_EVERY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_every_panel_start", default=False
)

_ONE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_one_panel_search", default=False
)


@contextlib.contextmanager
def one_search() -> Iterator[None]:
    """Fits of constant intensities to visits inside the block end where the
    first search ends, whatever its doubts: starting values for another fit.

    Examples
    --------
    >>> from surpyval.multistate._starts import (
    ...     one_search,
    ...     one_search_active,
    ... )
    >>> with one_search():
    ...     one_search_active()
    True
    >>> one_search_active()
    False
    """
    token = _ONE.set(True)
    try:
        yield
    finally:
        _ONE.reset(token)


def one_search_active() -> bool:
    """Whether the caller is inside :func:`one_search`."""
    return _ONE.get()


@contextlib.contextmanager
def every_start() -> Iterator[None]:
    """Panel fits inside the block are searched from every further start,
    wherever the first search ended.

    Examples
    --------
    >>> from surpyval.multistate._starts import (
    ...     every_start,
    ...     every_start_active,
    ... )
    >>> with every_start():
    ...     every_start_active()
    True
    >>> every_start_active()
    False
    """
    token = _EVERY.set(True)
    try:
        yield
    finally:
        _EVERY.reset(token)


def every_start_active() -> bool:
    """Whether the caller is inside :func:`every_start`."""
    return _EVERY.get()
