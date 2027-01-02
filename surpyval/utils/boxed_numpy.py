"""``autograd.numpy``, with a short way for arguments that carry no slope.

A function of ``autograd.numpy`` looks at every argument for one of
autograd's boxes, and calls the function of numpy it stands for where there
is none, about 1 us later. The bounds and the predictions ask the package's
formulas for values alone, on small arrays, hundreds of thousands of times,
and that look was a tenth to a quarter of their time.

Here each function asks the one question that decides it, whether an
argument's type is a box's, and calls numpy's own function with the same
arguments where none is: what ``autograd.numpy``'s does then, so the values
are the same to the last bit. Where one is, ``autograd.numpy``'s own function
is called. Everything else is ``autograd.numpy``'s own object.

A module uses it in the place of ``autograd.numpy``::

    from surpyval.utils import boxed_numpy as np

but not where a function of ``autograd.numpy`` is itself what is meant, as
in ``defvjp(np.exp, ...)``: these are other functions.
"""

from __future__ import annotations

from collections.abc import Callable
from types import FunctionType
from typing import Any

import autograd.numpy as _anp
import numpy as _numpy
from autograd.numpy import numpy_wrapper as _wrapper
from autograd.tracer import box_types as _BOXES

_PLAIN = frozenset({_numpy.ndarray, _numpy.float64, _numpy.bool_})
_NO_LIST = _PLAIN | {float, int, bool}


def _said_of(name: str) -> str:
    """What a function here says of itself. (Numpy's own text would be read
    as this module's, its examples as ours.)"""
    return f"``autograd.numpy.{name}``; see the module and ``numpy.{name}``."


def _quick(primitive: Callable[..., Any]) -> Callable[..., Any]:
    """The primitive of autograd, called only for a box."""
    plain = primitive.fun  # type: ignore[attr-defined]

    def function(*args: Any, **kwargs: Any) -> Any:
        for arg in args:
            if arg.__class__ in _BOXES:
                return primitive(*args, **kwargs)
        return plain(*args, **kwargs)

    function.__name__ = function.__qualname__ = primitive.__name__
    function.__doc__ = _said_of(primitive.__name__)
    # (what a primitive says of itself: ``parametric_fitter._unwrapped``)
    function.fun = plain  # type: ignore[attr-defined]
    function._is_autograd_primitive = True  # type: ignore[attr-defined]
    return function


def _quick_shape(primitive: Callable[..., Any], plain: Any) -> Any:
    """One of autograd's functions of the shape alone (``shape``, ``ndim``),
    which takes its arguments out of their boxes."""

    def function(*args: Any, **kwargs: Any) -> Any:
        for arg in args:
            if arg.__class__ in _BOXES:
                return primitive(*args, **kwargs)
        return plain(*args, **kwargs)

    function.__name__ = function.__qualname__ = primitive.__name__
    function.__doc__ = _said_of(primitive.__name__)
    function._is_primitive = True  # type: ignore[attr-defined]
    return function


def _names() -> dict[str, Any]:
    """The names of ``autograd.numpy``, its functions the short way: the
    primitives by :func:`_quick`, and those autograd wrote upon them
    (``where``, ``array``, ``concatenate``) the same code upon the quick
    ones."""
    made: dict[int, Any] = {}
    shapes = {f.__name__: f for f in _wrapper.notrace_functions}

    def of(value: Any, names: dict[str, Any], module: str) -> Any:
        if id(value) in made:
            return made[id(value)]
        out = value
        if getattr(value, "_is_autograd_primitive", False):
            out = _quick(value)
        elif getattr(value, "_is_primitive", False):
            plain = shapes.get(getattr(value, "__name__", ""))
            out = value if plain is None else _quick_shape(value, plain)
        elif isinstance(value, FunctionType) and value.__module__ == module:
            out = FunctionType(
                value.__code__,
                names,
                value.__name__,
                value.__defaults__,
                value.__closure__,
            )
            out.__kwdefaults__ = value.__kwdefaults__
            out.__doc__ = _said_of(value.__name__)
        made[id(value)] = out
        return out

    inner: dict[str, Any] = {}
    for key, value in vars(_wrapper).items():
        inner[key] = of(value, inner, _wrapper.__name__)
    outer: dict[str, Any] = {}
    for key, value in vars(_anp).items():
        outer[key] = of(value, outer, _anp.__name__)
    return outer


def _quick_where(own: Callable[..., Any]) -> Callable[..., Any]:
    """``where`` of three plain arguments, one of them numpy's own, is
    numpy's; ``own``, autograd's, else (which gives plain Python values
    for plain Python values)."""
    where = _numpy.where

    def function(condition: Any, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 2 and not kwargs:
            x, y = args
            c, a, b = condition.__class__, x.__class__, y.__class__
            if (c in _PLAIN or a in _PLAIN or b in _PLAIN) and not (
                c in _BOXES or a in _BOXES or b in _BOXES
            ):
                return where(condition, x, y)
        return own(condition, *args, **kwargs)

    function.__name__ = function.__qualname__ = "where"
    function.__doc__ = _said_of(own.__name__)
    return function


def _quick_array(own: Callable[..., Any]) -> Callable[..., Any]:
    """``array`` of an array or a number is numpy's; ``own``, autograd's,
    else (it looks for boxes inside a list)."""
    array = _numpy.array

    def function(A: Any, *args: Any, **kwargs: Any) -> Any:
        if A.__class__ in _NO_LIST:
            return array(A, *args, **kwargs)
        return own(A, *args, **kwargs)

    function.__name__ = function.__qualname__ = "array"
    function.__doc__ = _said_of(own.__name__)
    return function


globals().update(
    {
        key: value
        for key, value in _names().items()
        if not (key.startswith("__") and key.endswith("__"))
    }
)


globals()["where"] = _quick_where(globals()["where"])
globals()["array"] = _quick_array(globals()["array"])


def __getattr__(name: str) -> Any:
    return getattr(_anp, name)
