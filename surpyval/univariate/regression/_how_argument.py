"""``how=`` of a ``fit_from_df``, for the regressions whose ``fit`` has it
(#2423). ``fit_from_df`` is one method for all of them, and offers no option
that a model's own ``fit`` does not take: :func:`how_from_df` adds it."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, TypeVar

from ._penalty_argument import _with_parameters

F = TypeVar("F", bound=Callable[..., Any])

#: The method given to a ``fit_from_df``, for the ``fit`` it calls
_ASKED: ContextVar[str | None] = ContextVar(
    "surpyval_how_from_df", default=None
)

_DOC = """
        how : {'MLE', 'MOM', 'MPS'}, optional
            How the model is fitted, as for :meth:`fit`. Default
            ``'MLE'``, maximum likelihood.
"""


def how_from_df(fit_from_df: F) -> F:
    """``fit_from_df`` with a keyword ``how``, handed to the ``fit`` it
    calls. Put it outermost."""
    signature = inspect.signature(fit_from_df)

    @functools.wraps(fit_from_df)
    def wrapper(*args: Any, how: str = "MLE", **kwargs: Any) -> Any:
        token = _ASKED.set(how)
        try:
            return fit_from_df(*args, **kwargs)
        finally:
            _ASKED.reset(token)

    params = list(signature.parameters.values())
    keyword = inspect.Parameter(
        "how", inspect.Parameter.KEYWORD_ONLY, default="MLE"
    )
    variable = params and params[-1].kind is inspect.Parameter.VAR_KEYWORD
    params.insert(len(params) - int(bool(variable)), keyword)
    setattr(wrapper, "__signature__", signature.replace(parameters=params))
    wrapper.__doc__ = _with_parameters(fit_from_df.__doc__, _DOC)
    return wrapper  # type: ignore[return-value]


def how_asked() -> dict[str, str]:
    """What the ``fit`` called by a ``fit_from_df`` is given: nothing for
    maximum likelihood, which every ``fit`` does."""
    how = _ASKED.get()
    return {} if how is None or how == "MLE" else {"how": how}
