"""The other names some distributions and life models go by.

``Gauss`` is another name for ``Normal`` and ``Galton`` another name for
``LogNormal``; in ``surpyval.life_models``, ``Arrhenius`` is another name
for ``Exponential``. A model fitted with one of these names carries it:
its ``repr`` shows it, and it saves and loads as that name. Everywhere the
package asks *which* distribution or life model a model has (registries,
comparisons, candidate lists), it asks by the canonical name, so a model
fitted with an alias behaves exactly as one fitted with the canonical name.

Examples
--------
>>> from surpyval.utils.aliases import canonical_name
>>> [canonical_name(n) for n in ("Gauss", "galton", "Weibull")]
['Normal', 'LogNormal', 'Weibull']
>>> import surpyval as sp
>>> sp.Gauss.name, sp.Gauss.canonical_name
('Gauss', 'Normal')
"""

from collections.abc import Collection
from functools import lru_cache
from typing import Any, cast

from .own_law import (
    MAKES_OR_DRAWS,
    SAME_VALUES,
    family_of,
    is_a_law,
    keep_as_own,
    law_unchanged,
    seen_to_be_own,
)

__all__ = [
    "DISTRIBUTION_ALIASES",
    "LIFE_MODEL_ALIASES",
    "canonical_name",
    "canonical_life_model_name",
]

#: Each distribution alias and the canonical name of its distribution.
DISTRIBUTION_ALIASES: "dict[str, str]" = {
    "Gauss": "Normal",
    "Galton": "LogNormal",
}

#: Each life-model alias and the canonical name of its life model.
LIFE_MODEL_ALIASES: "dict[str, str]" = {
    "Arrhenius": "Exponential",
}

_LOWER = {k.lower(): v for k, v in DISTRIBUTION_ALIASES.items()}


def canonical_name(dist: Any) -> Any:
    """The canonical name of a distribution, or of a distribution name.

    ``dist`` is a distribution or a name. A distribution gives its
    ``canonical_name`` where it has one (``Gauss`` gives ``"Normal"``),
    else its ``name`` (``None`` when it has none). A name that is an alias
    (``"Gauss"``, ``"Galton"``, matched without regard to case) gives the
    canonical name (``"Normal"``, ``"LogNormal"``), any other name itself.

    What is known of a distribution is kept by this name. One whose functions
    were changed after it was made still has the ``name`` of SurPyval's, and
    gives ``"Weibull (changed)"``, as one of a class with changed functions
    is named when it is made.
    """
    if not isinstance(dist, str):
        canon = getattr(dist, "canonical_name", None)
        if not isinstance(canon, str):
            return getattr(dist, "name", None)
        family = _name_of(family_of(dist))
        if family is not None and canon == family:
            changed = getattr(dist, "_functions_changed", None)
            if changed is not None and changed():
                return f"{canon} (changed)"
        return canon
    return _LOWER.get(dist.lower(), dist)


@lru_cache(maxsize=None)
def _functions_of(kind: Any) -> "frozenset[str]":
    return frozenset(
        k
        for k in dir(kind)
        if callable(getattr(kind, k, None))
        and not k.startswith(MAKES_OR_DRAWS)
    )


def _is_the_class_s(dist: Any, name: str, function: Any) -> bool:
    """Whether ``function``, set on ``dist`` as ``name``, is what it has
    without: put back after another was there, or the same by another way."""
    if getattr(function, SAME_VALUES, False):
        return True
    behind = getattr(function, "__func__", None)
    return (
        behind is not None
        and behind is getattr(type(dist), name)
        and getattr(function, "__self__", None) is dist
    )


def has_functions_set(dist: Any) -> bool:
    """Whether a function of ``dist``'s class was replaced on the object
    alone, ``dist.log_sf = ...``: its likelihood and its answers are then the
    user's own, as a subclass's are, though its class is SurPyval's.

    Examples
    --------
    >>> import copy
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import has_functions_set
    >>> mine = copy.copy(surv.Weibull)
    >>> has_functions_set(mine)
    False
    >>> mine.log_sf = lambda x, *params: 0.5 * surv.Weibull.log_sf(x, *params)
    >>> has_functions_set(mine)
    True
    """
    if getattr(type(dist), "_functions_put_on", None) is not None:
        # (a law takes them into a class of its own: ``own_law.ALaw``)
        return True
    own = getattr(dist, "__dict__", None)
    if not own:
        return False
    replaced = own.keys() & _functions_of(cast(Any, type(dist)))
    return any(not _is_the_class_s(dist, k, own[k]) for k in replaced)


def class_behind(dist: Any) -> "type | None":
    """The class of the package that ``dist`` is a law of, by which a formula
    written for one law is chosen; ``None`` for a law of the user's own,
    which the formula is not of."""
    if is_a_law(dist):
        return family_of(dist) if is_own(dist) else None
    return None if has_functions_set(dist) else type(dist)


def is_own(dist: Any) -> bool:
    """Whether ``dist`` is one of SurPyval's own distributions, or processes
    of events, which are what its theorems are about. A user's subclass is
    one as long as nothing of the law is changed, whatever its name
    (``utils.own_law.law_unchanged``); one that changes a function, the
    support or the range of a parameter is not, nor is a custom distribution,
    nor a copy of one of ours with a function set on it
    (:func:`has_functions_set`). (Of a distribution made of another, a
    ``Discretize`` or a ``PromotionTime``, both have to be.)

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import is_own
    >>> class Same(type(surv.Weibull)):
    ...     __module__ = "mine"
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> is_own(surv.Weibull), is_own(Same("Weibull")), is_own(Mine("Mine"))
    (True, True, False)
    """
    law = is_a_law(dist)
    if law and seen_to_be_own(dist):
        return True
    from surpyval.univariate.parametric.parametric import (
        is_custom_distribution,
    )

    if law:
        if not law_unchanged(dist):
            return False
    elif family_of(dist) is not type(dist) or has_functions_set(dist):
        return False
    within = [getattr(dist, "dist", None), getattr(dist, "latency", None)]
    if law:  # (a process in two pieces, or on another clock)
        within.append(getattr(dist, "base", None))
    within = [inner for inner in within if inner is not None]
    if is_custom_distribution(dist) or not all(map(is_own, within)):
        return False
    if law and not within:
        keep_as_own(dist)
    return True


@lru_cache(maxsize=None)
def _name_of(family: "type | None") -> "str | None":
    import surpyval

    for name, law in list(vars(surpyval).items()):
        if type(law) is family and name not in DISTRIBUTION_ALIASES:
            return name
    return None


def family_name(dist: Any) -> str:
    """The canonical name of the family that ``dist`` is built on, changed or
    not: what its parameters are called and mean, and nothing that is known
    of its law. That of a law on no family is its own.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import canonical_name, family_name
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> canonical_name(Mine("Mine")), family_name(Mine("Mine"))
    ('Mine', 'Weibull')
    """
    return str(_name_of(family_of(dist)) or canonical_name(dist) or "")


def name_of_the_family(dist: Any) -> "str | None":
    """The canonical name of the distribution of SurPyval's that ``dist`` is
    under a name of the user's; ``None`` where it is none, or a changed one.
    What is known of the family is kept by that name."""
    name = _name_of(family_of(dist))
    if name is None or name == dist.name or not is_own(dist):
        return None
    return name


def name_here(dist: Any, names: "Collection[str]") -> "str | None":
    """The name by which the package has ``dist``, where that is one of
    ``names`` and nothing of its law is changed; else ``None``. For a model
    that is made of the package's own distribution of that name."""
    import surpyval

    if canonical_name(dist) not in names or not is_own(dist):
        return None
    if type(getattr(surpyval, dist.name, None)) is family_of(dist):
        return str(dist.name)
    return str(canonical_name(dist))


def called(dist: Any) -> str:
    """What a refusal calls ``dist``: its name, and that it is not the
    package's where it has the name of one."""
    name = str(getattr(dist, "name", None))
    changed = "changed)" not in name and name_is_ours(name)
    return f"{name} (changed)" if changed and not is_own(dist) else name


def name_is_ours(name: str) -> bool:
    """Whether the package has a distribution of that name."""
    import surpyval

    return is_a_law(getattr(surpyval, name, None))


def ours_behind(dist: Any) -> Any:
    """SurPyval's distribution that a distribution of the user's own is
    derived from, or else the one whose name it has (``Discretize`` of it,
    for a ``Discretize``): ``dist`` itself where it is SurPyval's, and
    ``None`` where there is none. What is proven of the one is not of the
    other, but is worth a warning.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import ours_behind
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> ours_behind(Mine("Mine")) is surv.Weibull
    True
    """
    import surpyval
    from surpyval.univariate.parametric.distributions.discretize import (
        DiscretizedFitter,
    )

    if is_own(dist):
        return dist
    if type(dist) is DiscretizedFitter:
        inner = ours_behind(dist.dist)
        return None if inner is None else DiscretizedFitter(inner)
    for cls in type(dist).__mro__:
        for law in list(vars(surpyval).values()):
            if type(law) is cls and is_own(law):
                named = getattr(surpyval, str(canonical_name(law)), None)
                return named if type(named) is cls else law
    named = getattr(surpyval, str(canonical_name(dist)), None)
    is_law = hasattr(named, "_validate_fit_inputs") and is_own(named)
    return named if is_law else None


def own_name(dist: Any) -> str:
    """The name of ``dist`` where it is one of SurPyval's own distributions
    (:func:`is_own`), by which a theorem about a family is chosen; ``""`` for
    any other, whatever it is called.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import own_name
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> own_name(surv.Weibull), own_name(Mine("Mine"))
    ('Weibull', '')
    """
    if dist is None or not is_own(dist):
        return ""
    name = str(getattr(dist, "name", ""))
    if family_of(dist) is type(dist):
        return name
    return name_of_the_family(dist) or name


def canonical_life_model_name(life_model: Any) -> Any:
    """The canonical name of a life model, or of a life-model name:
    ``"Arrhenius"`` gives ``"Exponential"``, any other name itself."""
    if not isinstance(life_model, str):
        canon = getattr(life_model, "canonical_name", None)
        if isinstance(canon, str):
            return canon
        return getattr(life_model, "name", None)
    return LIFE_MODEL_ALIASES.get(life_model, life_model)
