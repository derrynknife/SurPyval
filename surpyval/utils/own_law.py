"""What a law of the user's own does not take over from the family it is
built on.

A subclass of one of SurPyval's families may change the law (its hazard,
its survival function, its intensity). What the family has worked out for
its own law is then not true of the new one: an estimate in closed form, a
likelihood-ratio region, a proof that some data have no best fit. Such a
subclass gets the general method in the place of each (#2360). One that
changes nothing of the law keeps them, and so does one that brings its own.

Nor does it take over the rest of the law itself. A fit reads the logarithms
(``log_sf``, ``log_ff``, ``log_df``), and one that changes ``Hf`` and ``hf``
had those of the family, and was fitted as the family (#2360).
:func:`settle_law` makes what such a class does not define from what it does.
"""

import functools
import inspect
import sys
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from types import FunctionType
from typing import Any
from weakref import WeakKeyDictionary

import autograd.numpy as np
from autograd import elementwise_grad
from autograd.tracer import isbox

from surpyval.utils.warnings import ignoring_warnings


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
    settled(obj)
    if isinstance(obj, ALaw) and seen_to_be_own(obj):
        return getattr(obj, name, None)
    held = getattr(obj, "__dict__", {})
    if name not in held and (
        _holds(obj, law)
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
    settled(obj)
    if isinstance(obj, ALaw) and seen_to_be_own(obj):
        return False
    law = frozenset(law)
    return _holds(obj, law) or changes_law(type(obj), law)


def _holds(obj: Any, law: Iterable[str]) -> bool:
    """Whether ``obj`` itself holds a function of ``law``, and not one with
    the values of its class's (:data:`SAME_VALUES`)."""
    held = getattr(obj, "__dict__", {})
    return any(
        name in held and not getattr(held[name], SAME_VALUES, False)
        for name in law
    )


def drop_formulas(
    cls: type,
    law: Iterable[str],
    formulas: Iterable[str],
    general: "Callable[[], tuple[type, ...]]",
    asked_for: Iterable[str] = (),
) -> None:
    """Give the new class ``cls`` the general version of each of
    ``formulas`` that it would take over from a family of the package
    although it, or a class of the user's between the two, changes one of
    the functions ``law``.

    The general version is that of the first class of ``general()`` with
    one, ``None`` where there is none; and so each of ``asked_for``, but that
    one of these without a general version is not there at all, for those who
    ask whether it is (:class:`_NotThere`). A formula that a class of the
    user's defines holds for the law as it is in that class: it is kept
    until a class below that one changes the law again."""
    for name in taken_over(cls, law, formulas):
        setattr(cls, name, _general(name, general()))
    for name in taken_over(cls, law, asked_for):
        if hasattr(cls, name):
            setattr(cls, name, _general(name, general(), _NotThere(name)))


class _NotThere:
    """In the place of what a class has from its family and is to be without:
    as an attribute that it never had."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, kind: "type | None" = None) -> Any:
        raise AttributeError(
            f"{self.name} is of the family's own law, and not of this one"
        )


def _general(
    name: str, general: "tuple[type, ...]", without: Any = None
) -> Any:
    for kind in general:
        # (from the class's own names, so that a static method stays one)
        for each in kind.__mro__:
            if name in vars(each):
                return vars(each)[name]
    return without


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
        # (and ``ALaw``, of any class)
        *("_law_as_made", "_made_of_the_law", "_written_alone"),
        *("_family_behind", "_laws_behind"),
        *("__init__", "__repr__", "__str__"),
    }
)

#: What an object of a law holds that is not of the law.
_NOT_OF_THE_LAW = frozenset(
    {"name", "plot_x_scale", "y_ticks", "_looks_for_both"}
)

#: What starts the name of a function that makes a model or draws from one:
#: another in its place does not change what the law is.
MAKES_OR_DRAWS = ("fit", "_fit", "from_", "random", "_resampling")

#: What a function that the package itself sets on a copy of one of its laws
#: has, to say that its values are those of the class's.
SAME_VALUES = "_same_values_as_the_class"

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
    return isinstance(obj, ALaw)


def family_of(obj: Any) -> "type | None":
    """The class of the package that the class of ``obj`` is, or is built
    on; ``None`` where there is none."""
    kind = type(obj)
    if _ours(kind):
        return kind
    return next((each for each in kind.__mro__ if _ours(each)), None)


@lru_cache(maxsize=None)
def as_made(family: type) -> Any:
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
            made = as_made(kind)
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
    given = getattr(as_made(family), "__dict__", {})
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


#: What :func:`law_unchanged` has found of the objects of the package's own
#: classes. It is forgotten when anything of the object is set (``ALaw``).
_FOUND: "WeakKeyDictionary[Any, tuple[int, bool]]" = WeakKeyDictionary()

#: The objects of the package's own classes that are the package's and not
#: made of another law, with how much each holds: ``aliases.is_own`` is asked
#: a score of times in a fit. Forgotten with what is in ``_FOUND``.
_OWN: "WeakKeyDictionary[Any, int]" = WeakKeyDictionary()


def seen_to_be_own(obj: Any) -> bool:
    """Whether the law ``obj`` was found to be the package's before, and
    nothing of it was set since."""
    return _OWN.get(obj, -1) == len(vars(obj))


def keep_as_own(obj: Any) -> None:
    """Remember that the law ``obj`` is the package's, where it is of one of
    the package's classes (:func:`seen_to_be_own`)."""
    if _ours(type(obj)):
        _OWN[obj] = len(vars(obj))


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
    if _ours(type(obj)) and isinstance(obj, ALaw):
        # (with how much the object holds: a name can be written into
        # ``vars(obj)`` too)
        held = len(vars(obj))
        found = _FOUND.get(obj)
        if found is None or found[0] != held:
            found = _FOUND[obj] = held, _is_unchanged(obj)
        return found[1]
    return _is_unchanged(obj)


def _is_unchanged(obj: Any) -> bool:
    """:func:`law_unchanged`, looked at anew."""
    family = family_of(obj)
    if family is None or not is_a_law(obj):
        return False
    kind, made = type(obj), as_made(family)
    held = getattr(obj, "__dict__", {})
    given = getattr(made, "__dict__", {})
    if kind is family:
        # (one of the package's, which can hold what it was made with, but
        # no function, and nothing in the place of what its class has)
        put = {
            name
            for name in held.keys() - given.keys() - _PARTS - _NOT_OF_THE_LAW
            if not name.startswith(MAKES_OR_DRAWS)
            and not getattr(held[name], SAME_VALUES, False)
            and (hasattr(kind, name) or not _says_nothing(name))
        }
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
            if name.startswith(MAKES_OR_DRAWS):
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


#: The functions of a law that say how many are left, and those that say how
#: many fail: one of the first settles a law, one of the second alone does
#: not. In the order in which the others are made from them.
LEFT = ("Hf", "log_sf", "sf", "ff", "log_ff")
FAILING = ("hf", "log_hf", "log_df", "df")
_PROCESS = (("cif",), ("iif", "log_iif"))

_SAYS = {
    "Hf": "says how many are left",
    "cif": "says how many events are expected",
}


def written(cls: type, law: Iterable[str]) -> "frozenset[str]":
    """The functions ``law`` that the user wrote in ``cls`` itself, less what
    :func:`settle_law` made there; one put on the class since is theirs."""
    made = vars(cls).get("_made_of_the_law", {})
    alone = vars(cls).get("_written_alone", {})
    return frozenset(
        name
        for name in law
        if name in alone
        or name in vars(cls)
        and made.get(name) is not vars(cls)[name]
    )


def settle_law(cls: type, law: Iterable[str]) -> "dict[str, Any]":
    """What the user's class ``cls`` is to have of the functions ``law`` in
    the place of those that it would take over from the family although they
    are not of its law: each made from the ones that it, or a class of the
    user's that it is built on, defines. ``{}`` for a class that changes
    nothing, or whose parent is settled already.

    What is left (``Hf``, ``sf``, ...), or the expected number of events of a
    process, settles the law; its slope gives the
    hazard where none is defined. A hazard or a density alone does not: each
    of the others is then the family's as long as that hazard or density is
    (:func:`_differs`), and else says what to define, when it is asked. A
    change so narrow that it lies between the ages that are compared is
    missed, so a law with one has to have its own ``Hf``."""
    law = frozenset(law)
    process = "cif" in law
    lefts, fails = _PROCESS if process else (LEFT, FAILING)
    levels = []
    for kind in cls.__mro__:
        if _ours(kind):
            break
        levels.append((kind, written(kind, law)))
    first = next((kind for kind, names in levels if names), None)
    if first is None or (
        first is not cls and "_made_of_the_law" in vars(first)
    ):
        return {}

    def newest(which: "tuple[str, ...]") -> "tuple[int, list[str]]":
        for at, (_, names) in enumerate(levels):
            if names.intersection(which):
                return at, [name for name in which if name in names]
        return len(levels), []

    at, left = newest(lefts)
    since, failing = newest(fails)
    if since > at:
        # (that of an older law, before this one changed what is left)
        failing = []
    here = levels[0][1]
    found = {
        name: (_of_a_process if process else _of_the_others)(
            name, left, failing
        )
        for name in (*lefts, *fails)
        if name in law and name != "log_hf" and name not in here
        if name not in (*left, *failing)
    }
    if not left:
        # (a fit to ages alone reads the density and asks for nothing else)
        kind = levels[since][0]
        for name in {"df", "log_df"}.intersection(failing):
            alone = vars(kind).get("_written_alone", {})
            function = alone.get(name, vars(kind)[name])
            found[name] = _compared(name, function, failing)
    return found


def _of_the_others(name: str, left: "list[str]", failing: "list[str]") -> Any:
    """The function ``name`` of a law, made from the first of those that are
    ``left`` and the first of the ``failing`` ones."""
    if not left:
        return _not_settled(name, failing, "Hf")
    source, rate = left[0], failing[0] if failing else ""

    def Hf(self: Any, x: Any, *params: Any) -> Any:
        value = getattr(self, source)(x, *params)
        if source == "log_sf":
            return -value
        if source == "sf":
            return -np.log(value)
        return -np.log1p(-(value if source == "ff" else np.exp(value)))

    def log_sf(self: Any, x: Any, *params: Any) -> Any:
        return -self.Hf(x, *params)

    def sf(self: Any, x: Any, *params: Any) -> Any:
        return np.exp(-self.Hf(x, *params))

    def ff(self: Any, x: Any, *params: Any) -> Any:
        return -np.expm1(-self.Hf(x, *params))

    def log_ff(self: Any, x: Any, *params: Any) -> Any:
        return np.log(self.ff(x, *params))

    def before(self: Any, x: Any, *params: Any) -> Any:
        """The cumulative hazard that a hazard at ``x`` comes on top of."""
        if not self.discrete:
            return self.Hf(x, *params)
        # (of a count: that to the count before it)
        start = x - 1.0 <= self.support[0]
        held = self.Hf(np.where(start, x, x - 1.0), *params)
        return np.where(start, 0.0, held)

    def hf(self: Any, x: Any, *params: Any) -> Any:
        if rate == "log_hf":
            return np.exp(self.log_hf(x, *params))
        if rate == "log_df":
            return np.exp(self.log_df(x, *params) + before(self, x, *params))
        if rate == "df":
            return self.df(x, *params) * np.exp(before(self, x, *params))
        if self.discrete:
            step = self.Hf(x, *params) - before(self, x, *params)
            return -np.expm1(-step)
        return _slope(self, "Hf", "hf", x, params)

    def df(self: Any, x: Any, *params: Any) -> Any:
        return np.exp(self.log_df(x, *params))

    def log_df(self: Any, x: Any, *params: Any) -> Any:
        if rate == "df":
            return np.log(self.df(x, *params))
        if rate == "log_hf":
            log_h = self.log_hf(x, *params)
        else:
            log_h = np.log(self.hf(x, *params))
        H = before(self, x, *params)
        gone = H == np.inf
        if not np.any(gone):
            return log_h - H
        return np.where(gone, -np.inf, log_h - H)

    made = (Hf, log_sf, sf, ff, log_ff, hf, df, log_df)
    return next(each for each in made if each.__name__ == name)


def _numbers(value: Any) -> Any:
    while isbox(value):
        value = value._value
    return value


def _slope(law: Any, whole: str, rate: str, x: Any, params: Any) -> Any:
    """The slope of the function ``whole`` of ``law`` at ``x``, by autograd;
    refused where the function is not written so that it can be found."""
    function = getattr(law, whole)
    x = x * 1.0 if isbox(x) else np.asarray(x, dtype=float)
    unknown = ValueError(
        f"The {rate} of {law.name} is the slope of its {whole}, which could "
        f"not be found. Write {whole} with autograd.numpy in the place of "
        f"numpy, or define def {rate}(self, x, *params) too."
    )
    with ignoring_warnings():
        try:
            slope = elementwise_grad(function)(x, *params)
        except (TypeError, NotImplementedError) as error:
            raise unknown from error
    found = _numbers(slope)
    if np.asarray(found).dtype.kind != "f":
        raise unknown
    if np.size(found) and not np.any(found):
        # (a function that autograd does not see through has a slope of 0)
        at, given = _numbers(x), [_numbers(p) for p in params]
        step = function(at, *given) - function(at * (1 - 1e-6), *given)
        if np.any(np.isfinite(step) & (step != 0)):
            raise unknown
    return slope


#: How near a function of the user's has to be to the family's for the law to
#: be the same (relative; of a logarithm, absolute where that is below 1).
_AGREES = 1e-6

#: At how many ages up to the last one asked for the two are compared.
_EVENLY = 200


def _ages_to_compare(
    law: Any, made: Any, x: Any, params: "list[Any]"
) -> "Iterator[tuple[Any, list[Any]]]":
    """The ages at which :func:`_differs` compares, with the parameters at
    each: those asked for; 200 spread evenly up to the last of them; and
    those by which 1%, 2%, ... 99% of the family have failed. Of parameters
    for each row, one row's for each age in turn."""
    yield x, params
    grid = np.linspace(0.0, 1.0, _EVENLY + 1)[1:]
    shares = np.arange(1, 100) / 100.0
    rows = max([np.size(p) for p in params], default=1)

    def in_turn(size: int) -> "list[Any]":
        at = np.arange(size) % rows
        return [p if np.size(p) == 1 else np.ravel(p)[at] for p in params]

    # (as many as there are rows, so that each has its turn)
    if rows > 1:
        grid = np.resize(grid, max(grid.size, rows))
        shares = np.resize(shares, max(shares.size, rows))
    seen = x[np.isfinite(x)]
    process = hasattr(made, "cif")
    low = float(np.asarray(made.support, dtype=float)[0])
    if process:
        low = 0.0
    elif not np.isfinite(low):
        first = made.qf(np.full(rows, 0.001), *in_turn(rows))
        low = float(np.min(first[np.isfinite(first)], initial=np.inf))
    if seen.size and np.isfinite(low) and np.max(seen) > low:
        ages = low + (np.max(seen) - low) * grid
        if getattr(law, "discrete", False):
            ages = np.round(ages)
        yield ages, in_turn(ages.size)
    if not process:
        yield made.qf(shares, *in_turn(shares.size)), in_turn(shares.size)


def _differs(
    law: Any, made: Any, name: str, x: Any, params: Any
) -> "str | None":
    """Where the function ``name`` of ``law``, which the user wrote, is not
    that of the family (``made``, an object of it), in words; ``None`` where
    it is the same at every age of :func:`_ages_to_compare`, for the ages
    ``x`` that are asked for and the parameters ``params``. Only ages at
    which the family has a cumulative hazard of 1e-8 to 30 are compared:
    beyond them a steadier formula is not the same to rounding.

    A change between two of those ages is not seen: a law with a narrow one
    has to have its own ``Hf``."""
    x = np.asarray(_numbers(x), dtype=float)
    process = hasattr(made, "cif")
    with np.errstate(all="ignore"), ignoring_warnings():
        for age, given in _ages_to_compare(
            law, made, x, [_numbers(p) for p in params]
        ):
            whole = (made.cif if process else made.Hf)(age, *given)
            theirs = _as_written(law, name)(age, *given)
            if hasattr(made, name):
                ours = getattr(made, name)(age, *given)
            else:
                ours = np.log(made.hf(age, *given))
            size = np.abs(ours)
            if name.startswith("log"):
                size = np.maximum(size, 1.0)
            asked = (whole > 1e-8) & (process | (whole < 30))
            asked = asked & np.isfinite(ours)
            off = asked & ~(np.abs(theirs - ours) <= _AGREES * size)
            if np.any(off):
                at, one, other = (
                    np.broadcast_to(v, np.shape(off))[off].flat[0]
                    for v in (age, theirs, ours)
                )
                return (
                    f"{name} at {float(at):.6g} is {float(one):.6g}, and the "
                    f"family's {float(other):.6g}"
                )
    return None


def _as_written(law: Any, name: str) -> Any:
    """The function ``name`` of ``law`` as the user wrote it."""
    for kind in type(law).__mro__:
        alone = vars(kind).get("_written_alone", {})
        if name in alone:
            return alone[name].__get__(law)
    return getattr(law, name)


def _refuse_another_law(
    law: Any, name: str, failing: "list[str]", needed: str, x: Any, params: Any
) -> Any:
    """An object of the family of ``law``, for its function ``name``; refused
    where what the user wrote, ``failing``, is not the family's."""
    made = as_made(family_of(law))
    try:
        where = [
            _differs(law, made, theirs, x, params)
            for theirs in (() if made is None else failing)
        ]
    except TypeError:
        where = ["it has other parameters"]
    if made is not None and not any(where):
        return made
    found = "".join([f": {w}" for w in where if w][:1])
    called = " and ".join(failing)
    raise ValueError(
        f"The law of {law.name} has its own {called}, and nothing that "
        f"{_SAYS[needed]}, so its {name} is not known (that of the "
        f"family does not go with it{found}). Define def "
        f"{needed}(self, x, *params) too; where that is still the "
        f"family's, let it return super().{needed}(x, *params)."
    )


def _not_settled(name: str, failing: "list[str]", needed: str) -> Any:
    """The function ``name`` where the ones that the user wrote, ``failing``,
    do not settle the law: the family's where theirs are the family's too,
    written in another way, and refused where they are not."""

    def of_the_family(self: Any, x: Any, *params: Any) -> Any:
        made = _refuse_another_law(self, name, failing, needed, x, params)
        return getattr(made, name)(x, *params)

    of_the_family.__name__ = name
    return of_the_family


def _compared(name: str, function: Any, failing: "list[str]") -> Any:
    """The density ``function`` that the user wrote with nothing that says
    how many are left, where it is the family's by another formula."""

    def density(self: Any, x: Any, *params: Any) -> Any:
        _refuse_another_law(self, "Hf", failing, "Hf", x, params)
        return function(self, x, *params)

    density.__name__ = name
    vars(density)["_was_written"] = function
    return density


def _of_a_process(name: str, left: "list[str]", failing: "list[str]") -> Any:
    """The function ``name`` of a process, as :func:`_of_the_others`."""
    if not left and name == "cif":
        return _not_settled(name, failing, "cif")

    def iif(self: Any, x: Any, *params: Any) -> Any:
        if "log_iif" in failing:
            return np.exp(self.log_iif(x, *params))
        return _slope(self, "cif", "iif", x, params)

    def log_iif(self: Any, x: Any, *params: Any) -> Any:
        return np.log(self.iif(x, *params))

    return iif if name == "iif" else log_iif


def _put_on(function: Callable) -> Callable:
    """``function``, which was put on an object and takes no ``self``, as a
    method of its class."""

    # (without functools.wraps: what looks behind a wrapper would find the
    # function that takes no ``self``)
    def method(self: Any, x: Any, *params: Any, **kwargs: Any) -> Any:
        return function(x, *params, **kwargs)

    method.__doc__ = getattr(function, "__doc__", None)
    vars(method)["_was_put_on"] = function
    return method


def _with_functions(kind: type, functions: "dict[str, Callable]") -> type:
    """The class ``kind`` with ``functions`` of the user's own law."""
    made: dict[str, Any] = {n: _put_on(f) for n, f in functions.items()}
    made.update(
        __module__="changed",
        __reduce_ex__=_taken_apart,
        _functions_put_on=(kind, functions),
    )
    return type(kind.__name__, (kind,), made)


def _taken_apart(self: Any, protocol: Any) -> Any:
    # (its class is no module's: it is made again)
    return _of_a_changed_object, (*self._functions_put_on, vars(self))


def _of_a_changed_object(
    kind: type, functions: "dict[str, Callable]", state: dict
) -> Any:
    law: Any = object.__new__(_with_functions(kind, functions))
    vars(law).update(state)
    return law


def settled(obj: Any) -> None:
    """Have ``obj``, where it is a law, take in the functions that were put
    on its class since that was made. Asked before a law is used."""
    if isinstance(obj, ALaw):
        obj._whole()


def asked_by_super(
    function: Callable, alone: "Callable[[], Callable] | None" = None
) -> Callable:
    """``function``, of a class of the package, worked out for the family.

    A law of the user's own that is built on the family has each function of
    a law, and each answer from them, for itself (:meth:`ALaw._own_each`): so
    the family's is only asked for by ``super()``, and asks for the family's
    others in turn, and not for theirs, which can be made of this one.
    ``alone`` gives the function without that: ``function``, if none."""

    @functools.wraps(function)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self._family_behind is not None:
            self = self._as_one_of(self._family_behind)
        return function(self, *args, **kwargs)

    return without_it(wrapped, alone or (lambda: function))


def without_it(wrapped: Callable, alone: "Callable[[], Callable]") -> Callable:
    """``wrapped``, that knows what it is without the look at whose law it is
    asked for: ``alone()``. (With itself beside it, as a decorator of the
    user's can copy the attributes of what it is around.)"""
    vars(wrapped)["_alone"] = wrapped, alone
    return wrapped


def _alone(function: Any) -> Any:
    """What ``function`` is without the look at whose law it is asked for."""
    while True:
        pair = getattr(function, "__dict__", {}).get("_alone")
        if pair is None or pair[0] is not function:
            return function
        function = pair[1]()


def _of_the_law_of(kind: type, function: Callable) -> Callable:
    """``function`` of the user's class ``kind``, worked out for the law of
    ``kind`` where one of a class with another law, built on that one, asks
    for it by ``super()``."""

    @functools.wraps(function)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kind in self._laws_behind:
            self = self._as_one_of(kind)
        return function(self, *args, **kwargs)

    return without_it(wrapped, lambda: function)


class ALaw:
    """A base for the distributions and the processes: what keeps the law of
    a user's class, or of an object with functions of the user's put on it,
    in one piece (:func:`settle_law`)."""

    #: The names of the functions that are the law.
    _functions_of_the_law: "tuple[str, ...]" = ()

    #: The names of what else is asked of a law: its quantiles, its mean.
    _asked_of_the_law: "tuple[str, ...]" = ()

    #: The family of the package that a class of the user's is built on,
    #: where it changes the law; ``None`` for every other.
    _family_behind: "type | None" = None

    #: The classes of the user's with an older law that it is built on.
    _laws_behind: "tuple[type, ...]" = ()

    #: The class that an object had, and the functions of its law that were
    #: put on it since (``__setattr__``); ``None`` where there are none.
    _functions_put_on: "tuple[type, dict[str, Callable]] | None" = None

    @classmethod
    def _settle_the_law(cls) -> None:
        """What a new class is given of its own; for one of the user's again
        where a function of its law was put on the class since."""
        law = cls._functions_of_the_law
        for name in () if _ours(cls) else (*law, *cls._asked_of_the_law):
            held = vars(cls).get(name)
            if isinstance(held, (staticmethod, classmethod)):
                # (one that takes no ``self``)
                setattr(cls, name, _put_on(held.__get__(None, cls)))
        as_made = vars(cls).get("_law_as_made", {})
        for name, function in vars(cls).get("_written_alone", {}).items():
            if vars(cls).get(name) is as_made.get(name):
                setattr(cls, name, function)
        setattr(cls, "_written_alone", {})
        theirs = written(cls, law)
        for name in vars(cls).get("_made_of_the_law", {}):
            if name not in theirs and name in vars(cls):
                delattr(cls, name)
        made = settle_law(cls, law)
        for name, function in made.items():
            setattr(cls, name, function)
        cls._finish_the_law()
        cls._own_each()
        if not _ours(cls):
            own = {name: vars(cls)[name] for name in law if name in vars(cls)}
            alone = {
                name: vars(function)["_was_written"]
                for name, function in made.items()
                if "_was_written" in vars(function)
            }
            vars_made = {n: own[n] for n in made if n not in alone}
            setattr(cls, "_law_as_made", own)
            setattr(cls, "_made_of_the_law", vars_made)
            setattr(cls, "_written_alone", alone)

    @classmethod
    def _finish_the_law(cls) -> None:
        """What else a class is given once its functions are there."""

    @classmethod
    def _own_each(cls) -> None:
        """Have each function of a law, and each answer from them, know whose
        law it is for: a class of the user's that changes the law gets each
        for itself, so that what it has from the ones it is built on is only
        asked for by ``super()``."""
        law = cls._functions_of_the_law
        if _ours(cls):
            for name in cls._asked_of_the_law:
                held = vars(cls).get(name)
                if isinstance(held, FunctionType) and _alone(held) is held:
                    setattr(cls, name, asked_by_super(held))
            return
        cls._family_behind, cls._laws_behind = None, ()
        if not changes_law(cls, law):
            return
        cls._family_behind = next((k for k in cls.__mro__ if _ours(k)), None)
        theirs = [k for k in cls.__mro__ if not _ours(k) and k is not object]
        changed = next(k for k in theirs if not vars(k).keys().isdisjoint(law))
        cls._laws_behind = tuple(theirs[theirs.index(changed) + 1 :])
        for name in (*law, *cls._asked_of_the_law):
            held = inspect.getattr_static(cls, name, None)
            if isinstance(held, FunctionType):
                setattr(cls, name, _of_the_law_of(cls, _alone(held)))

    def _as_one_of(self, kind: type) -> Any:
        """This law as one of the class ``kind`` that it is built on, with
        all that it holds."""
        law: Any = object.__new__(kind)
        vars(law).update(vars(self))
        return law

    def _whole(self) -> None:
        """Settle the law again where a function of it was put on the class
        of the user's since that was made."""
        if _ours(type(self)):
            return
        law = self._functions_of_the_law
        for kind in reversed(type(self).__mro__):
            as_made = vars(kind).get("_law_as_made")
            if as_made is not None and any(
                vars(kind).get(name) is not as_made.get(name) for name in law
            ):
                kind._settle_the_law()  # type: ignore[attr-defined]

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute. A function of the law that is put on an object,
        in the place of its class's, makes the object one of a class of its
        own, as if the user had written that: the rest of its law, and what
        is found from it, are then its own too (#2360)."""
        _FOUND.pop(self, None)
        _OWN.pop(self, None)
        if (
            name not in self._functions_of_the_law
            or not callable(value)
            or getattr(value, SAME_VALUES, False)
        ):
            super().__setattr__(name, value)
            return
        kind, functions = self._functions_put_on or (type(self), {})
        if getattr(value, "__self__", None) is self:
            # (what it had there before is put back, as a patch does)
            before = getattr(value.__func__, "_was_put_on", None)
            if before is None:
                functions = {n: f for n, f in functions.items() if n != name}
                self._put(kind, functions)
                return
            value = before
        self._put(kind, {**functions, name: value})

    def __delattr__(self, name: str) -> None:
        _FOUND.pop(self, None)
        _OWN.pop(self, None)
        kind, functions = self._functions_put_on or (type(self), {})
        if name not in functions:
            super().__delattr__(name)
            return
        self._put(kind, {n: f for n, f in functions.items() if n != name})

    def _put(self, kind: type, functions: "dict[str, Callable]") -> None:
        """Make the object one of ``kind`` with ``functions`` of its own."""
        self.__class__ = (
            _with_functions(kind, functions) if functions else kind
        )
        self._law_was_put()

    def _law_was_put(self) -> None:
        """What an object does when its law is changed."""
