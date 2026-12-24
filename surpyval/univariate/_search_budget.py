"""What a search with a budget counts (``ON_STEP``): in a module of its
own, as the searches and the distributions both read it."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

#: Called at each likelihood that a likelihood-ratio search asks for and at
#: each step of a quantile's solver (``solve_log_tails``), where the search
#: under way has a budget (``InsideSearches``); ``None`` where it has none.
ON_STEP: ContextVar[Callable[[], None] | None] = ContextVar(
    "surpyval_lr_on_step", default=None
)
