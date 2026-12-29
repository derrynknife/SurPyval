"""A regression's fitter for likelihoods of which nothing is differentiated.

The fitters' formulas are written with autograd's numpy, which looks for a box
in every argument of every operation; their distributions look at every call
for missing times, times outside the support and text. A likelihood-ratio
search takes thousands of likelihoods of the same times at plain numbers, and
some two thirds of each went on that. Here the same code runs without
(``parametric_fitter.untraced``): the same operations in the same
order, so the same likelihood to the bit
(``tests/univariate/regression/test_untraced_fitter.py``).

One likelihood differentiates by itself: that of rows given a window with next
to no chance takes slopes in the ages (``parametric._since_entry``). It is the
fitter's own, and so is any function that is given a box.
"""

from __future__ import annotations

import copy
from types import FunctionType, MethodType
from typing import Any

import numpy as np
from autograd.tracer import isbox

from surpyval.univariate.parametric.parametric_fitter import (
    OUTSIDE_SUPPORT,
)
from surpyval.univariate.parametric.parametric_fitter import (
    untraced as untraced_function,
)
from surpyval.utils.aliases import SAME_VALUES, has_functions_set, is_own

from ._likelihood import _neg_ll_given_windows

#: The functions that a likelihood asks a fitter for, by name; those that they
#: ask for in turn are found by it
_ASKED = (
    "neg_ll",
    "log_df",
    "log_sf",
    "log_ff",
    "df",
    "sf",
    "ff",
    "hf",
    "Hf",
    "_log_window",
    "_log_ff_far",
    "_log_df_far",
)


def _given_windows(model: Any, *args: Any) -> Any:
    return _neg_ll_given_windows(model._traced, *args)


def _unless_boxed(formula: Any, own: Any) -> Any:
    """``formula``, and ``own`` where an argument is a box."""

    def chosen(self: Any, *args: Any, **named: Any) -> Any:
        if any(isbox(each) for each in args):
            return own(*args, **named)
        return formula(self, *args, **named)

    setattr(chosen, SAME_VALUES, True)
    return chosen


def _own_function(kind: type, name: str) -> Any:
    """The plain function of the package that ``name`` is on the class
    ``kind``; ``None`` for anything else (a property, one that is wrapped, one
    of the user's)."""
    for each in kind.__mro__:
        if name in vars(each):
            found = vars(each)[name]
            ours = (
                isinstance(found, FunctionType)
                and found.__module__.startswith("surpyval.")
                and found.__closure__ is None
                and not hasattr(found, "__wrapped__")
            )
            return found if ours else None
    return None


def _names_in(code: Any) -> set[str]:
    out = set(code.co_names)
    for each in code.co_consts:
        if hasattr(each, "co_names"):
            out |= _names_in(each)
    return out


def _quick(
    dist: Any, name: str, seen: dict[int, Any], made: dict[int, Any]
) -> Any:
    """``dist``'s function ``name`` for an array of times: inside its checks
    where one look at the times and the parameters says that they change
    nothing, and as it is elsewhere. ``seen`` has the arrays, those of the
    data, that were looked at once, and ``made`` the functions done."""
    own = getattr(dist, name)
    checked = getattr(getattr(type(dist), name, None), "_unchecked", None)
    inside = None
    if checked is not None and checked[0] is getattr(type(dist), name):
        inside = getattr(checked[1], "_inside", None)
    if inside is None or not getattr(inside, "_untraced_plain", False):
        return own
    formula = untraced_function(inside.__wrapped__, made)
    low, high = (float(v) for v in dist.support)

    def quick(self: Any, x: Any, *params: Any) -> Any:
        if seen.get(id(x)) is not x:
            if type(x) is not np.ndarray or x.dtype != float or not x.size:
                return own(x, *params)
            # (nan is in neither)
            if not (low <= x.min() and x.max() <= high):
                return own(x, *params)
        if any(not isinstance(p, (np.ndarray, np.floating)) for p in params):
            return own(x, *params)
        with np.errstate(over="ignore", divide="ignore"):
            return formula(self, x, *params)

    setattr(quick, SAME_VALUES, True)
    return quick


def untraced(fitter: Any, data: Any) -> Any:
    """``fitter`` with its functions, and its distribution's, for parameters
    that autograd is not tracing; for likelihoods of ``data``."""
    out = copy.copy(fitter)
    out._traced = fitter
    # What was made of each function, by its ``id``. (Not kept for the next
    # fitter: a function has its module's names as they were then.)
    made = {id(_neg_ll_given_windows): _given_windows}
    dist = getattr(fitter, "dist", None)
    if (
        dist is not None
        and is_own(dist)
        and not getattr(dist, "discrete", False)
    ):
        out.dist = quick = copy.copy(dist)
        # (the class's own, put back on ``dist`` after another was there)
        for name, value in vars(dist).items():
            if getattr(value, "__self__", None) is dist:
                delattr(quick, name)
        low, high = (float(v) for v in dist.support)
        seen = {
            id(x): x
            for x in (data.x_o, data.x_r, data.x_l, data.x_il, data.x_ir)
            if type(x) is np.ndarray and x.dtype == float and x.size
            if low <= x.min() and x.max() <= high
        }
        for name in OUTSIDE_SUPPORT:
            one = _quick(dist, name, seen, made)
            if isinstance(one, FunctionType):
                setattr(quick, name, MethodType(one, quick))
            if getattr(fitter, name + "_dist", None) is not None:
                setattr(out, name + "_dist", getattr(quick, name))
    kind, left, known = type(fitter), list(_ASKED), set(_ASKED)
    theirs = has_functions_set(fitter)
    while left:
        name = left.pop()
        found = _own_function(kind, name)
        if found is None or (theirs and name in vars(fitter)):
            continue
        one = _unless_boxed(
            untraced_function(found, made), getattr(fitter, name)
        )
        setattr(out, name, MethodType(one, out))
        more = _names_in(found.__code__) - known
        known |= more
        left += [each for each in more if hasattr(kind, each)]
    return out
