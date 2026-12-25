"""A ``fit_bayes`` that refuses by name, for the families the Bayesian
engines do not carry.

Every Bayesian fit in SurPyval is priors times a likelihood of a fixed,
finite set of parameters, turned into a posterior in closed form, on a
grid or by the Laplace approximation (:mod:`surpyval.bayes`). A family
with no such likelihood (a baseline hazard that is a step at every
failure, an estimating equation that is not a likelihood) has no
``fit_bayes``, nor yet do the joint and degradation path models, whose
likelihoods integrate random effects for every unit. Random effects
integrated out are not in themselves a reason: the parametric frailty
regressions, whose frailties are integrated out as ``fit`` integrates
them, have a ``fit_bayes`` (:mod:`surpyval.bayes.frailty`). A model that
holds its likelihood region can be given one from that
(:class:`surpyval.bayes.region.RegionTarget`).

Asking a family that has none for its ``fit_bayes`` is refused with a
``ValueError`` that names the family, says why, and says what to use
(principle 2), in place of Python's ``AttributeError``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

#: Why a model with a baseline that is not a finite set of parameters
#: has no Bayesian fit here.
NO_FINITE_BASELINE = (
    "its baseline is estimated without a parametric form (a step at "
    "every failure time, or none at all), so its likelihood has no "
    "fixed, finite set of parameters for the Bayesian engines (closed "
    "form, grid, Laplace) to put priors on"
)

#: Why a non-parametric estimate has none.
STEP_FUNCTION = (
    "it estimates a step function, which has no fixed, finite set of "
    "parameters for the Bayesian engines (closed form, grid, Laplace) to put "
    "priors on"
)
#: Why a parametric model has none yet.
NO_TARGET = "no Bayesian target is written for its likelihood"


class _Refuse:
    """What a refused ``fit_bayes`` is when it is reached: called, it
    raises. (An object of a module-level class, not a local function,
    so that a model that keeps a reference to it still pickles.)"""

    def __init__(self, method: str, message: str) -> None:
        self.__name__ = method
        self.__doc__ = "Refuses: " + message
        self.message = message

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise ValueError(self.message)


class _Refusal:
    """The descriptor behind :func:`refuses_fit_bayes`: reached from the
    class or from an instance, it gives a callable that raises."""

    def __init__(self, name: str, why: str, instead: str) -> None:
        self.public = name
        self.why = why
        self.instead = instead
        self.method = "fit_bayes"

    def __set_name__(self, owner: Any, name: str) -> None:
        self.method = name

    def message(self) -> str:
        return (
            f"{self.public} has no {self.method}: {self.why}. "
            f"{self.instead}"
        )

    def __get__(self, obj: Any, objtype: Any = None) -> Callable[..., Any]:
        return _Refuse(self.method, self.message())


def refuses_fit_bayes(
    name: str,
    why: str,
    instead: str,
    methods: tuple[str, ...] = ("fit_bayes", "fit_bayes_from_df"),
) -> Callable[[type[T]], type[T]]:
    """A class decorator giving the class (and its instances) a
    ``fit_bayes`` and a ``fit_bayes_from_df`` that raise a
    ``ValueError``: ``"<name> has no fit_bayes: <why>. <instead>"``.

    Parameters
    ----------
    name : str
        The family as the user writes it (``"IntervalCoxPH"``).
    why : str
        Why the Bayesian engines do not carry it, as a clause.
    instead : str
        What to use, as a sentence: something that works for the data
        the family takes.
    methods : tuple of str, optional
        Which it refuses: both, or ``("fit_bayes_from_df",)`` for a family
        whose ``fit_bayes`` takes arrays alone.

    Examples
    --------
    >>> from surpyval.utils.no_bayes import refuses_fit_bayes
    >>> @refuses_fit_bayes(
    ...     "Steps", "its baseline is a step function",
    ...     "Use WeibullPH.fit_bayes.")
    ... class Steps:
    ...     pass
    >>> try:
    ...     Steps().fit_bayes([1.0, 2.0])
    ... except ValueError as err:
    ...     print(err)
    Steps has no fit_bayes: its baseline is a step function. Use \
WeibullPH.fit_bayes.
    """

    def decorate(cls: type[T]) -> type[T]:
        for method in methods:
            refusal = _Refusal(name, why, instead)
            refusal.method = method
            setattr(cls, method, refusal)
        return cls

    return decorate
