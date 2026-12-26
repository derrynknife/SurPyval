"""What a law of the user's own does not take over from the family it is
built on.

A subclass of one of SurPyval's families may change the law (its hazard,
its survival function, its intensity). What the family has worked out for
its own law is then not true of the new one: an estimate in closed form, a
likelihood-ratio region, a proof that some data have no best fit. Such a
subclass gets the general method in the place of each (#2360). One that
changes nothing of the law keeps them, and so does one that brings its own.
"""

import inspect
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any


def _ours(kind: type) -> bool:
    """Whether ``kind`` is a class of the package (its tests' are not)."""
    module = kind.__module__
    return module.startswith("surpyval.") and not module.startswith(
        "surpyval.tests."
    )


def taken_over(
    cls: type, law: Iterable[str], names: Iterable[str]
) -> list[str]:
    """Those of ``names`` that the user's class ``cls`` takes over although
    it, or a class of the user's between it and the one they are from,
    changes one of the functions ``law``."""
    if _ours(cls):
        return []
    law = frozenset(law)
    found = []
    for name in names:
        for kind in cls.__mro__:
            if name in vars(kind) or _ours(kind):
                break
            if not law.isdisjoint(vars(kind)):
                found.append(name)
                break
    return found


def changes_law(cls: type, law: Iterable[str]) -> bool:
    """Whether ``cls`` is a class of the user's with a law of its own."""
    # (no class has an attribute without a name)
    return bool(taken_over(cls, law, [""]))


def formula(obj: Any, law: Iterable[str], name: str) -> Any:
    """The formula ``name`` of ``obj``, or ``None`` where the law it was
    made for has been changed since: :func:`drop_formulas` sees the classes
    as they are made, and this a function of ``law`` that was put on the
    object itself, or on a class of the user's, afterwards."""
    held = getattr(obj, "__dict__", {})
    if name not in held and (
        not frozenset(law).isdisjoint(held)
        or taken_over(type(obj), law, [name])
        or (_of_the_family(type(obj), name) and ranges_changed(obj))
    ):
        return None
    return getattr(obj, name, None)


def _of_the_family(cls: type, name: str) -> bool:
    """Whether ``cls`` has ``name`` from a class of the package."""
    return _ours(next((k for k in cls.__mro__ if name in vars(k)), object))


def own_law(obj: Any, law: Iterable[str]) -> bool:
    """Whether the law of ``obj`` is not that of a class of the package: a
    class of the user's, or the object itself, has a function of ``law``, or
    another support or range of a parameter."""
    return functions_changed(obj, law) or ranges_changed(obj)


def functions_changed(obj: Any, law: Iterable[str]) -> bool:
    """Whether a class of the user's, or the object itself, has a function of
    ``law``."""
    law = frozenset(law)
    held = getattr(obj, "__dict__", {})
    return not law.isdisjoint(held) or changes_law(type(obj), law)


def drop_formulas(
    cls: type,
    law: Iterable[str],
    formulas: Iterable[str],
    general: "Callable[[], tuple[type, ...]]",
) -> None:
    """Give the new class ``cls`` the general version of each of
    ``formulas`` that it would take over from a family of the package
    although it, or a class of the user's between the two, changes one of
    the functions ``law``.

    The general version is that of the first class of ``general()`` with
    one, ``None`` where there is none. A formula that a class of the
    user's defines holds for the law as it is in that class: it is kept
    until a class below that one changes the law again."""
    for name in taken_over(cls, law, formulas):
        setattr(cls, name, _general(name, general()))


def _general(name: str, general: "tuple[type, ...]") -> Any:
    for kind in general:
        # (from the class's own names, so that a static method stays one)
        for each in kind.__mro__:
            if name in vars(each):
                return vars(each)[name]
    return None


#: What Python itself writes in a class, and what says only how an object of
#: it is made and shown (what it was made with is looked at on the object).
_OF_ANY_CLASS = frozenset(
    {
        *vars(type("_", (), {})),
        *("__qualname__", "__annotations__", "__annotate__"),
        *("__annotate_func__", "__annotations_cache__", "__type_params__"),
        *("__firstlineno__", "__static_attributes__", "__conditional__"),
        *("__abstractmethods__", "_abc_impl", "__orig_bases__"),
        # (a copy, or a pickle, of an object writes this one)
        "__slotnames__",
        *("__init__", "__repr__", "__str__"),
    }
)

#: What an object of a law holds that is not of the law.
_NOT_OF_THE_LAW = frozenset({"name", "plot_x_scale", "y_ticks"})

#: The parts of a law that is made of another.
_PARTS = frozenset({"dist", "latency", "base", "effort"})


def _laws_of() -> "tuple[type, ...]":
    """The classes that every law of the package is built on."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    # (not imported here: it is asked while the package is being imported,
    # and there is no process before its module is)
    module = sys.modules.get("surpyval.recurrent.parametric.counting_process")
    process = getattr(module, "CountingProcess", None)
    return (ParametricFitter,) + (() if process is None else (process,))


def is_a_law(obj: Any) -> bool:
    """Whether ``obj`` is a distribution, or a process of events."""
    return isinstance(obj, _laws_of())


def family_of(obj: Any) -> "type | None":
    """The class of the package that the class of ``obj`` is, or is built
    on; ``None`` where there is none."""
    return next((kind for kind in type(obj).__mro__ if _ours(kind)), None)


@lru_cache(maxsize=None)
def _as_made(family: type) -> Any:
    """An object of the class ``family`` of the package as it makes it, with
    which one is compared; ``None`` where that takes more than a name."""
    for given in ((), ("law",)):
        try:
            return family(*given)
        except Exception:  # (made of something else)
            continue
    return None


@lru_cache(maxsize=None)
def _names_of(law: type) -> "frozenset[str]":
    """Every name that the class ``law`` of the package, or one of the
    package's that is built on it, has."""
    names, kinds = set(_PARTS), [law]
    while kinds:
        kind = kinds.pop()
        if _ours(kind):
            names.update(dir(kind))
            made = _as_made(kind)
            names.update(getattr(made, "__dict__", {}))
            kinds += type.__subclasses__(kind)
    return frozenset(names)


def _says_nothing(name: str) -> bool:
    """Whether the package never asks a law for ``name``."""
    return not name.startswith("_") and not any(
        name in _names_of(law) for law in _laws_of()
    )


def _plain(value: Any) -> Any:
    """The function that a class was given, without the word that a user's
    fitter adds to its models (``utils.fitter_repr.ToldApart``)."""
    value = getattr(value, "__func__", value)
    while getattr(value, "_told_apart", False):
        value = value.__wrapped__
    return value


def _same(one: Any, other: Any) -> bool:
    """Whether two values are the same, ``nan`` as ``nan`` too."""
    if one is other:
        return True
    if type(one) is not type(other):
        numbers = (int, float)
        if not (isinstance(one, numbers) and isinstance(other, numbers)):
            return False
    if isinstance(one, dict):
        return one.keys() == other.keys() and all(
            _same(one[key], other[key]) for key in one
        )
    if isinstance(one, (list, tuple)):
        return len(one) == len(other) and all(map(_same, one, other))
    if isinstance(one, (int, float)):
        return bool(one == other or (one != one and other != other))
    return isinstance(one, str) and one == other


@lru_cache(maxsize=None)
def _takes_more(family: type) -> bool:
    """Whether the class ``family`` is made with more than a name: with how
    many parameters it has, or of what."""
    made_with = inspect.signature(family).parameters
    return bool(set(made_with) - {"name"})


@lru_cache(maxsize=None)
def _of_as_many(family: type, k: int) -> Any:
    """An object of ``family`` with ``k`` parameters, or ``None``."""
    try:
        return family("law", k)
    except Exception:  # (made of something else)
        return None


def ranges_changed(obj: Any) -> bool:
    """Whether ``obj`` has another support, other parameters or another range
    of one than the family of the package it is of gives it. (Not told of one
    of a family that is made of something, where the parameters are others:
    the knots of a spline.)"""
    family = family_of(obj)
    held = getattr(obj, "__dict__", {})
    if family is None or "bounds" not in held:
        return False
    given = getattr(_as_made(family), "__dict__", {})
    names, k = held.get("parameter_names"), held.get("k")
    if _takes_more(family) and not _same(names, given.get("parameter_names")):
        if not isinstance(k, int):
            return False
        given = getattr(_of_as_many(family, k), "__dict__", {})
    if not given:
        return False
    parts = ("k", "parameter_names", "bounds", "support")
    return not all(
        _same(held.get(name), given.get(name))
        for name in (*parts, "support_param_index")
    )


def known_class(obj: Any) -> str:
    """The name of the class of the package that ``obj`` is a law of, by
    which the proofs know it; ``""`` for a changed one."""
    from .aliases import is_own

    family = family_of(obj) if is_own(obj) else None
    return "" if family is None else family.__name__


def law_unchanged(obj: Any) -> bool:
    """Whether ``obj``, a law of the package or one built on it, is known to
    be the package's as it is: nothing of its functions, its support, the
    ranges of its parameters or how they are searched for is another one.
    What cannot be told is taken for a change.

    Of a class of the user's, every name that it, or a class between it and
    the family, defines has to be one that the package never asks for, and
    what the object holds has to be what the family gives it.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.own_law import law_unchanged
    >>> class Renamed(type(surv.Weibull)):
    ...     __module__ = "mine"
    >>> class Halved(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> law_unchanged(Renamed("Life")), law_unchanged(Halved("Life"))
    (True, False)
    """
    family = family_of(obj)
    if family is None or not is_a_law(obj):
        return False
    kind, made = type(obj), _as_made(family)
    held = getattr(obj, "__dict__", {})
    given = getattr(made, "__dict__", {})
    if kind is family:
        # (one of the package's, which can hold what it was made with, but
        # no function, and nothing in the place of what its class has)
        put = held.keys() - given.keys() - _PARTS
        if any(
            callable(held[name]) or (made is not None and hasattr(kind, name))
            for name in put
        ):
            return False
        return not ranges_changed(obj)
    if made is None:
        return False
    for each in kind.__mro__:
        if each in family.__mro__:
            continue
        if _ours(each):
            return False
        for name, value in vars(each).items():
            if name in _OF_ANY_CLASS or _says_nothing(name):
                continue
            theirs = inspect.getattr_static(family, name, None)
            if theirs is None or _plain(value) is not _plain(theirs):
                return False
    return given.keys() <= held.keys() and all(
        name in _NOT_OF_THE_LAW
        or (
            _same(value, given[name]) if name in given else _says_nothing(name)
        )
        for name, value in held.items()
    )
