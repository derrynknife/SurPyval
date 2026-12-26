"""What a law of the user's own does not take over from the family it is
built on.

A subclass of one of SurPyval's families may change the law (its hazard,
its survival function, its intensity). What the family has worked out for
its own law is then not true of the new one: an estimate in closed form, a
likelihood-ratio region, a proof that some data have no best fit. Such a
subclass gets the general method in the place of each (#2360). One that
changes nothing of the law keeps them, and so does one that brings its own.
"""

from collections.abc import Callable, Iterable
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
    ):
        return None
    return getattr(obj, name, None)


def own_law(obj: Any, law: Iterable[str]) -> bool:
    """Whether the law of ``obj`` is not that of a class of the package: a
    class of the user's, or the object itself, has a function of ``law``."""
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
