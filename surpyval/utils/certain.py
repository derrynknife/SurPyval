"""Which values of the bound being asked for are certain: the same whatever
units a bootstrap draws.

Where the data allow one resample only, its refits do not spread, and a bound
read from them is ``nan`` (``surpyval._bootstrap``): that they agree says
nothing. But a survival is 1 before anything has failed, and an incidence 0
before the first event, for any units. Those stay, as they are with a hundred
units and with every other kind of bound.

What is asked for is noted as a bound method is entered (:class:`asking`, in
the decorators that bound methods share, and :func:`asks_a_bound` for one that
has neither), and read only where a bootstrap has a single refit to go by.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

F = TypeVar("F", bound=Callable[..., Any])

_ASKED: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
    "surpyval_bound_asked", default=None
)

#: The values that a function takes where it is certain
_PROBABILITY = (0.0, 1.0)
_CERTAIN = {
    **dict.fromkeys(("sf", "R", "ff", "F", "cif"), _PROBABILITY),
    "Hf": (0.0, np.inf),
    **dict.fromkeys(("mcf", "iif", "df", "hf"), (0.0,)),
}
#: What the methods that are of one function are of
_OF = {
    "cb": "sf",
    "sf_cb": "sf",
    "cs_cb": "sf",
    "next_failure_sf_cb": "sf",
    "reliability_cb": "sf",
    "next_reliability_cb": "sf",
    "cif_cb": "cif",
    "total_cif_cb": "cif",
    "mcf_cb": "mcf",
    "total_mcf_cb": "mcf",
    "iif_cb": "iif",
    "total_iif_cb": "iif",
}


class asking:
    """Within it, the bound asked for is ``method`` (by its ``signature``) of
    these arguments. (A class, as ``wald_maximum``'s is.)"""

    def __init__(
        self, signature: inspect.Signature, name: str, args: tuple, kwargs: Any
    ) -> None:
        self.asked = (signature, name, args, kwargs)

    def __enter__(self) -> None:
        self._token = _ASKED.set(self.asked)

    def __exit__(self, *raised: Any) -> None:
        _ASKED.reset(self._token)


def is_a_bound(name: str) -> bool:
    """Whether a method of this name gives bounds: ``cb``, ``cif_cb``,
    ``cb_tvc``."""
    return "cb" in name.split("_")


def asks_a_bound(method: F) -> F:
    """A decorator of a bound method that notes what is asked for, for one
    that has neither ``keeps_query_shape`` nor ``wald_needs_a_maximum``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.certain import asks_a_bound, certain
    >>> class Model:
    ...     @asks_a_bound
    ...     def cb(self, x, on="sf"):
    ...         return certain(np.array([1.0, 0.7]))
    >>> Model().cb([1, 2])
    array([ True, False])
    >>> Model().cb([1, 2], on="hf")
    array([False, False])
    """
    # (``validation`` imports ``shapes``, which imports this)
    from surpyval.utils.validation import not_a_caller

    signature, name = inspect.signature(method), method.__name__

    @functools.wraps(method)
    def bound(self: Any, *args: Any, **kwargs: Any) -> Any:
        with asking(signature, name, (self, *args), kwargs):
            return method(self, *args, **kwargs)

    return not_a_caller(bound)


def _values() -> tuple[tuple, npt.NDArray | None]:
    """The values that are certain for the bound asked for, and where the
    query itself makes it so (``None`` where it does not)."""
    asked = _ASKED.get()
    if asked is None:
        return (), None
    signature, name, args, kwargs = asked
    try:
        given = signature.bind(*args, **kwargs)
    except TypeError:
        return (), None
    given.apply_defaults()
    of = given.arguments
    if name.startswith("quantile"):
        # (the ends of the support, at p = 0 and 1)
        p = np.ravel(np.asarray(of.get("p", np.nan), dtype=float))
        return (np.inf, -np.inf), (p == 0) | (p == 1)
    if name in ("rmst_cb", "mean_cb"):
        # (nothing has failed by tau)
        tau = of.get("tau")
        return () if tau is None or np.ndim(tau) else (float(tau),), None
    on = of.get("on") or _OF.get(name)
    if on == "cif" and type(args[0]).__module__.startswith(
        "surpyval.recurrent"
    ):
        # (an expected number of events, which can be 1)
        on = "mcf"
    return _CERTAIN.get(str(on), ()), None


def some_are_certain() -> bool:
    """Whether the bound asked for can be of a value that is certain."""
    values, where = _values()
    return bool(values) or where is not None


def certain(values: npt.ArrayLike) -> npt.NDArray:
    """Which of ``values``, those of the bound asked for, are the same
    whatever the resample. None where what is asked for is not known, or is a
    parameter."""
    v = np.asarray(values, dtype=float)
    known, where = _values()
    out = np.isin(v, known)
    if where is not None and where.size == v.size:
        out = out | where.reshape(v.shape)
    return out
