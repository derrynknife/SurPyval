"""The unit a model's data was in (#845): a label, for display and
storage only.

``fit``, ``fit_from_df`` and ``from_params`` take ``unit=`` -- any unit,
not only of time (``"hours"``, ``"km"``, ``"cycles"``, ``"pump starts"``)
-- and the model keeps it as ``model.unit``, shows it in its ``repr`` and
on the axes of its plots, and saves it in ``to_dict``. The label is kept
exactly as it was typed (``"mm/s"`` stays ``"mm/s"``, ``"hrs"`` stays
``"hrs"``), apart from spaces at its ends. pint works behind the scenes
only: where two labels are compared (the data's and the fit's, two
datasets combined, two models compared), :func:`same_unit` reads both
with pint, so ``"h"`` and ``"hours"`` agree, and the label kept is the
one typed for the result. Nothing is converted: a tool that combines
models (RePyability, say) converts with pint from these labels.

It is ``unit``, not ``units``: in SurPyval "units" are the items measured
(a degradation model's ``units`` are its unit ids).

pint is imported only when a unit is given, so ``import surpyval`` does
not load it (#470).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from surpyval.utils.asked_fit import fit_asked_of
from surpyval.utils.ways_out import (
    in_bayesian_words,
    refuse_other_letters,
    takes_ranges,
)

__all__ = [
    "normalise_unit",
    "same_unit",
    "unit_symbol",
    "axis_label",
    "label_axes",
    "set_unit",
    "takes_unit",
]

# Counts that reliability data are measured in, which pint does not know
# or knows as something else: its ``cycle`` is an angle (a turn). Each is
# a dimension of its own, so ``"cycles"`` reads as ``"cycle"`` and a
# kilocycle is a thousand of them.
_COUNTS = (
    "cycle = [cycle] = cyc",
    "start = [start]",
    "demand = [demand]",
    "landing = [landing]",
    "flight = [flight]",
    "mission = [mission]",
    "operation = [operation] = op",
    "actuation = [actuation]",
)
_COUNT_NAMES = frozenset(d.split("=")[0].strip() for d in _COUNTS)

# Symbols that read better on an axis than pint's: a year is "a" (annum).
_SYMBOLS = {"year": "yr"}


@functools.lru_cache(maxsize=1)
def _registry() -> Any:
    try:
        import pint
    except ImportError as err:  # pragma: no cover - a declared dependency
        raise ImportError(
            "unit= needs pint, which SurPyval depends on: pip install pint"
        ) from err
    registry: Any = pint.UnitRegistry(on_redefinition="ignore")
    for definition in _COUNTS:
        registry.define(definition)
    return registry


@functools.lru_cache(maxsize=256)
def _parse(text: str) -> Any:
    """The pint unit ``text`` names, or None. Tried as written, then in
    lower case for a word written with capitals (``"Hours"``): pint's
    names are case sensitive, and ``"Mm"`` and ``"mm"`` are different
    units, so only a failed spelling is retried."""
    registry = _registry()
    for candidate in dict.fromkeys((text, text.lower())):
        try:
            parsed = registry.parse_units(candidate)
        except Exception:
            continue
        if str(parsed) != "dimensionless":
            return parsed
    return None


def normalise_unit(unit: Any) -> str | None:
    """``unit`` as a model stores it: the label exactly as typed (only
    spaces at its ends removed); None for None (unknown). A pint unit
    passed directly is stored by its name. The label is not rewritten by
    pint (#1218, decided 13 Nov 2026): ``"mm/s"`` is shown and saved as
    ``"mm/s"``; :func:`same_unit` reads labels with pint where they are
    compared.

    Public as ``surpyval.utils.normalise_unit``, for a tool that stores
    labels the way SurPyval's models do.

    Examples
    --------
    >>> from surpyval.utils import normalise_unit
    >>> normalise_unit("hrs"), normalise_unit("mm/s"), normalise_unit("°C")
    ('hrs', 'mm/s', '°C')
    >>> normalise_unit("  pump starts ")
    'pump starts'
    """
    if unit is None:
        return None
    if hasattr(unit, "dimensionality") and not isinstance(unit, str):
        # A pint unit (or a quantity's unit) passed directly
        unit = str(getattr(unit, "units", unit))
    if not isinstance(unit, str):
        raise TypeError(
            "unit must be text naming the unit of the data, such as "
            f"'hours', 'km' or 'cycles'; got {type(unit).__name__}."
        )
    text = unit.strip()
    if not text:
        raise ValueError(
            "unit must name the unit of the data, such as 'hours', 'km' "
            "or 'cycles'; leave it out (None) when the unit is unknown."
        )
    return text


def same_unit(a: str | None, b: str | None) -> bool:
    """Whether the labels ``a`` and ``b`` name the same unit: the same
    text (runs of spaces aside), or units pint reads as equal (``"h"``,
    ``"hrs"``, ``"hours"`` and ``"hour"``; ``"mm/s"`` and
    ``"millimeter / second"``, as files saved before labels were kept as
    typed hold them). None (unknown) is the same only as None. Counts
    are their own units: ``"cycles"`` is a cycle, not pint's angle, and
    is not the same as ``"starts"``. Nothing is converted: ``"h"`` and
    ``"min"`` are both times but not the same unit.

    Public as ``surpyval.utils.same_unit``, for a tool that combines
    models (RePyability, say) and must check they are in one unit.

    Parameters
    ----------
    a, b : str or None
        Unit labels, as a model's ``unit`` holds them.

    Returns
    -------
    bool

    Examples
    --------
    >>> from surpyval.utils import same_unit
    >>> same_unit("h", "hours"), same_unit("mm/s", "millimeter / second")
    (True, True)
    >>> same_unit("h", "km"), same_unit("pump starts", "pump  starts")
    (False, True)
    >>> same_unit("h", "min"), same_unit(None, None), same_unit("h", None)
    (False, True, False)
    """
    if a is None or b is None:
        return a is None and b is None
    ta, tb = " ".join(a.split()), " ".join(b.split())
    if ta == tb:
        return True
    pa, pb = _parse(ta), _parse(tb)
    return pa is not None and pb is not None and pa == pb


def unit_symbol(unit: str | None) -> str | None:
    """The short form of ``unit``: pint's symbol (``"h"``,
    ``"km"``, ``"kWh"``, ``"°C"``; ``"yr"`` for a year), the plural of a
    count (``"cycles"``), or the text as stored for a unit pint does not
    know. (Axes show the label as typed, see :func:`axis_label`.)

    Examples
    --------
    >>> from surpyval.utils.units import unit_symbol
    >>> unit_symbol("hour"), unit_symbol("kilometer"), unit_symbol("cycle")
    ('h', 'km', 'cycles')
    >>> unit_symbol("pump starts")
    'pump starts'
    """
    if unit is None:
        return None
    parsed = _parse(unit)
    if parsed is None:
        return unit
    name = str(parsed)
    if name in _SYMBOLS:
        return _SYMBOLS[name]
    if _is_count(parsed):
        return name + "s"
    return f"{parsed:~P}"


def _is_count(parsed: Any) -> bool:
    """Whether the pint unit ``parsed`` is one of the counts of
    ``_COUNTS`` (or a multiple of one: a kilocycle)."""
    dims = dict(parsed.dimensionality)
    return len(dims) == 1 and next(iter(dims)).strip("[]") in _COUNT_NAMES


def axis_label(unit: str | None, default: str = "Time") -> str:
    """The label of an axis that measures the data's ``unit``:
    ``default`` alone where the unit is unknown, and otherwise named by
    what the unit measures (read with pint), with the label as typed --
    ``"Time (hrs)"``, ``"Distance (km)"``, and ``"Usage (cycles)"`` for a
    count, an energy or a unit pint does not know
    (``"Usage (pump starts)"``).

    Examples
    --------
    >>> from surpyval.utils.units import axis_label
    >>> axis_label(None), axis_label("hrs"), axis_label("km")
    ('Time', 'Time (hrs)', 'Distance (km)')
    >>> axis_label("cycles"), axis_label("pump starts")
    ('Usage (cycles)', 'Usage (pump starts)')
    """
    if unit is None:
        return default
    parsed = _parse(unit)
    what = "Usage"
    if parsed is not None:
        dims = dict(parsed.dimensionality)
        if dims == {"[time]": 1}:
            what = "Time"
        elif dims == {"[length]": 1}:
            what = "Distance"
    return f"{what} ({unit})"


def label_axes(ax: Any, unit: str | None, ylabel: str) -> None:
    """Label a plot's axes where they have no label yet: the time axis by
    :func:`axis_label` and the other ``ylabel``, so a caller's own labels
    (or an earlier plot's on the same axes) stay."""
    if not ax.get_xlabel():
        ax.set_xlabel(axis_label(unit))
    if not ax.get_ylabel():
        ax.set_ylabel(ylabel)


def set_unit(model: Any, unit: Any) -> Any:
    """Store ``unit`` (normalised) on ``model`` and return it."""
    model.unit = normalise_unit(unit)
    return model


R = TypeVar("R")


def _refuse_second_clock(owner: Any, qualname: str, given: list) -> Any:
    """The refusal of a second clock (``x2``, or its columns) by a fit
    that takes one clock only: a ``ValueError`` naming the argument and
    the fits that take two clocks, in place of Python's ``TypeError``."""
    if owner is not None and hasattr(owner, "fit"):
        cls = owner if isinstance(owner, type) else type(owner)
        name = getattr(owner, "name", None)
        if not (isinstance(name, str) and name.isidentifier()):
            name = cls.__name__.rstrip("_")
        where = f"{name}.{qualname.rsplit('.', 1)[-1]}"
    else:
        where = qualname
    return ValueError(
        f"{where} does not take {', '.join(given)}: it fits one clock. A "
        "life on a main clock (hours) with a second, subordinate clock "
        "(starts, cycles, landings) read at the same moments is fitted by "
        "the two-clock fits, e.g. WeibullEquivalence.fit(x, x2=...) "
        "(Equivalence(dist) for the other distributions)."
    )


def takes_unit(method: Callable[..., R]) -> Callable[..., R]:
    """Give a ``fit``, ``fit_from_df`` or ``from_params`` an optional
    keyword ``unit=``, stored on the model it returns (see
    :func:`normalise_unit`; checked before the fit runs). Its signature
    shows the keyword, and its return type is kept for a type checker
    (which cannot be told of one added keyword, so it is told of any).
    Applied to a method that already has the keyword, it is returned as
    it is."""
    if getattr(method, "_takes_unit", False):
        return method
    # (every public ``fit`` has this wrapper, so it is also where one with
    # no ``xl`` and ``xr`` is given them)
    method = takes_ranges(method)
    signature = inspect.signature(method)
    if "unit" in signature.parameters:
        return method

    # Every public ``fit`` has this wrapper, so it is also where a ``w``
    # given to a fit that takes no weights is refused, with a ValueError
    # saying what to use (principle 2), not Python's TypeError.
    weight_arg = {
        "fit": "w",
        "fit_from_df": "w_col",
        "fit_bayes": "w",
        "fit_bayes_from_df": "w_col",
    }.get(method.__name__)
    any_keyword = any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in signature.parameters.values()
    )
    # (the other keywords of a fit_from_df are its fit's options, and a
    # column is none of them)
    if weight_arg in signature.parameters or (
        any_keyword and weight_arg != "w_col"
    ):
        weight_arg = None

    # ... and a second clock (``x2``, the two-clock fits' ``Equivalence``)
    # given to a fit that takes none, with what to use instead.
    clock_args = [
        name
        for name in {
            "fit": ("x2",),
            "fit_from_df": (
                "x2_col",
                "x2l_col",
                "x2r_col",
                "tl2_col",
                "x2_name",
            ),
        }.get(method.__name__, ())
        if name not in signature.parameters
    ]

    # ... and any other letter of the data model the fit does not take
    # (principle 1), with the models that take it.
    check_letters = refuse_other_letters(method)
    bayesian = method.__name__.startswith("fit_bayes")

    @functools.wraps(method)
    def wrapper(*args: Any, unit: Any = None, **kwargs: Any) -> R:
        check_letters(args, kwargs)
        given = [name for name in clock_args if name in kwargs]
        if given:
            raise _refuse_second_clock(
                args[0] if args else None, method.__qualname__, given
            )
        if weight_arg is not None and weight_arg in kwargs:
            from surpyval.utils.weights import refuse_unsupported_weights

            raise refuse_unsupported_weights(
                args[0] if args else None,
                method.__qualname__,
                weight_arg,
                module=method.__module__,
            )
        canonical = normalise_unit(unit)
        with fit_asked_of(args[0] if args else None):
            if bayesian:
                with in_bayesian_words():
                    model = method(*args, **kwargs)
            else:
                model = method(*args, **kwargs)
        if canonical is not None and model is not None:
            held = getattr(model, "unit", None)
            if held is not None and not same_unit(held, canonical):
                # The data (a SurpyvalData or EventHistoryData with a
                # unit) gave the model its unit (#945)
                raise ValueError(
                    f"The data's ages are in {held!r}, but unit={unit!r} "
                    "was given to the fit: a model is in the unit of its "
                    "data (no conversion is made), so leave unit= out, or "
                    "convert the data."
                )
            try:
                setattr(model, "unit", canonical)
            except AttributeError:
                pass
        return model

    params = list(signature.parameters.values())
    keyword = inspect.Parameter(
        "unit", inspect.Parameter.KEYWORD_ONLY, default=None
    )
    at = len(params)
    if params and params[-1].kind is inspect.Parameter.VAR_KEYWORD:
        at -= 1
    params.insert(at, keyword)
    setattr(wrapper, "__signature__", signature.replace(parameters=params))
    setattr(wrapper, "_takes_unit", True)
    return wrapper
