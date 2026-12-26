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

from typing import Any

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
    """
    if not isinstance(dist, str):
        canon = getattr(dist, "canonical_name", None)
        if isinstance(canon, str):
            return canon
        return getattr(dist, "name", None)
    return _LOWER.get(dist.lower(), dist)


def is_own(dist: Any) -> bool:
    """Whether ``dist`` is one of SurPyval's own distributions, or processes
    of events, which are what its theorems are about. A user's subclass, or
    custom distribution, can have any name, and any density under it. (Of a
    distribution made of another, a ``Discretize`` or a ``PromotionTime``,
    both have to be.)

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.aliases import is_own
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    >>> is_own(surv.Weibull), is_own(Mine("Weibull"))
    (True, False)
    """
    from surpyval.univariate.parametric.parametric import (
        is_custom_distribution,
    )

    module = f"{type(dist).__module__}."
    ours = module.startswith("surpyval.")
    if not ours or module.startswith("surpyval.tests."):
        return False
    within = (getattr(dist, "dist", None), getattr(dist, "latency", None))
    return not is_custom_distribution(dist) and all(
        is_own(inner) for inner in within if inner is not None
    )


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
        for law in vars(surpyval).values():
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
    >>> own_name(surv.Weibull), own_name(Mine("Weibull"))
    ('Weibull', '')
    """
    if dist is None or not is_own(dist):
        return ""
    return str(getattr(dist, "name", ""))


def canonical_life_model_name(life_model: Any) -> Any:
    """The canonical name of a life model, or of a life-model name:
    ``"Arrhenius"`` gives ``"Exponential"``, any other name itself."""
    if not isinstance(life_model, str):
        canon = getattr(life_model, "canonical_name", None)
        if isinstance(canon, str):
            return canon
        return getattr(life_model, "name", None)
    return LIFE_MODEL_ALIASES.get(life_model, life_model)
