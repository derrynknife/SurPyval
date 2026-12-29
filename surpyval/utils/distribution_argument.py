"""What was given where a distribution is taken, and which was meant.

``Frailty(Weibull)``, ``PH(LogNormal)`` and the fits with a ``dist=`` take a
distribution: the object a user fits with, ``surpyval.Weibull``. A regression
fitter, a fitted model, a class or a name in its place is refused here, where
it is given, and not by an ``AttributeError`` of the fit that is asked for
later (principle 2).
"""

from __future__ import annotations

from typing import Any

from surpyval.utils.own_law import settled
from surpyval.utils.ways_out import public_name


def require_distribution(
    given: Any, takes: str, use: str = "surpyval.{}"
) -> None:
    """Refuse ``given`` where it is not a distribution. ``takes`` is what
    takes one (``"Frailty"``), and ``use`` how it is written there
    (``"Frailty({})"``).

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.distribution_argument import (
    ...     require_distribution,
    ... )
    >>> require_distribution(sp.Weibull, "Frailty", "Frailty({})")
    >>> require_distribution(sp.WeibullPH, "Frailty", "Frailty({})")
    Traceback (most recent call last):
    ...
    ValueError: Frailty takes a distribution (Weibull, LogNormal, ...); \
got WeibullPH, which fits another model. Use Frailty(Weibull).
    """
    settled(given)
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    if isinstance(given, ParametricFitter):
        return
    raise ValueError(
        f"{takes} takes a distribution (Weibull, LogNormal, ...); got "
        f"{described(given)}.{which_was_meant(given, use)}"
    )


def described(given: Any) -> str:
    """``given`` in a few words, for a refusal of it."""
    if isinstance(given, type):
        return f"the class {given.__name__}"
    if isinstance(given, str):
        return f"the string {given!r}"
    if hasattr(given, "fit"):
        return f"{public_name(given, '')}, which fits another model"
    if hasattr(given, "params"):
        return f"a fitted model ({type(given).__name__})"
    return f"{given!r:.60}"


def which_was_meant(given: Any, use: str = "surpyval.{}") -> str:
    """The sentence naming the distribution that ``given`` is of (the
    baseline of a regression fitter or of a fitted model, the instance of a
    class, the bearer of a name); ``""`` where it is of none."""
    found = distribution_of(given)
    return f" Use {use.format(found)}." if found else ""


def distribution_of(given: Any) -> str | None:
    """The public name of the distribution that ``given`` is of, as
    :func:`which_was_meant` finds it.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.distribution_argument import distribution_of
    >>> distribution_of("weibull"), distribution_of(sp.LogNormalAFT)
    ('Weibull', 'LogNormal')
    """
    import surpyval
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    name = given
    if isinstance(given, type):
        name = given.__name__.strip("_")
    elif not isinstance(given, str):
        for attribute in ("dist", "distribution"):
            inner = getattr(given, attribute, None)
            if isinstance(inner, ParametricFitter):
                name = inner.name
    known = {
        public.lower(): public
        for public in dir(surpyval)
        if isinstance(getattr(surpyval, public), ParametricFitter)
    }
    return known.get(name.lower()) if isinstance(name, str) else None
