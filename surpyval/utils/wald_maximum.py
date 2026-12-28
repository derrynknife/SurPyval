"""A Wald bound where the likelihood has no finite maximum.

A Wald bound comes from the curvature of the log-likelihood at its maximum.
A fit whose ``maximum`` is ``"no finite maximum"`` has none: a parameter ran
off, and the curvature is that of the point where the search stopped, which
says nothing of the data (a Poisson fitted to zeros had an upper bound of
6e157). So a Wald bound on what ran off, or on anything that depends on it,
is ``nan``, with one warning that says what to use instead. A bound that
does not depend on it stays.

:func:`wald_needs_a_maximum` puts that rule on a bound method, and is the
one place it is written. A model says what is its own to say, in up to two
methods:

- ``_wald_that_stays(name, given)``: which of the bounds asked of the method
  ``name`` with the arguments ``given`` do not depend on what ran off, as
  ``True``, ``False`` or one ``bool`` for each row of the answer. A model
  that does not know says ``False``, the default: no bound is given that is
  not known to be right. It is never decided from the size of an eigenvalue.
- ``_ways_without_wald(name, given)``: the bounds that answer on such a fit,
  in words (``"method='lr'"``); empty, the default, for none.

A fit whose maximum is at the end of a parameter's range (a Geometric with
``p`` at 1, which its ``_at_an_end`` says) has no curvature there either: its
likelihood is still rising where the range ends. Its Wald bounds are ``nan``
too, with that reason.

Only those two are acted on. Every other fit's bounds are the method's own,
called as if the rule were not there.
"""

import contextlib
import contextvars
import functools
import inspect
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar

import numpy as np

from surpyval.utils.certain import asking
from surpyval.utils.validation import not_a_caller
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

F = TypeVar("F", bound=Callable[..., Any])

#: The bounds on a unit that has outlived some age
_GIVEN_SURVIVAL = ("mrl_cb", "cs_cb")

#: Whether the bounds are to be given as computed (:func:`wald_as_computed`)
_AS_COMPUTED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_wald_as_computed", default=False
)


#: Whether a bound that stays is being worked out (:func:`wald_at_the_limit`)
_AT_THE_LIMIT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_wald_at_the_limit", default=False
)


@contextlib.contextmanager
def taking_the_limit(at: bool = True) -> Iterator[None]:
    """Work out a bound that stays (:func:`wald_at_the_limit`)."""
    token = _AT_THE_LIMIT.set(at)
    try:
        yield
    finally:
        _AT_THE_LIMIT.reset(token)


def wald_at_the_limit() -> bool:
    """Whether the Wald bound being worked out is one that stays, of a fit
    with no finite maximum. A model whose curvature where the search stopped
    is no good for it (all but level along what ran off, it is mostly
    rounding there) gives the curvature with what ran off held instead, which
    is that of the limit."""
    return _AT_THE_LIMIT.get()


@contextlib.contextmanager
def wald_as_computed() -> Iterator[None]:
    """Give the Wald bounds of a fit with no finite maximum as they are
    computed from the curvature where the search stopped, for code that wants
    a scale to start a search or a grid from and not a bound.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.utils.no_maximum import fit_anyway
    >>> from surpyval.utils.wald_maximum import wald_as_computed
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     with fit_anyway():
    ...         model = sp.NegativeBinomial.fit([3, 4, 4, 5, 5, 5, 6, 6, 7])
    ...     bound = model.param_cb("r")
    ...     with wald_as_computed():
    ...         scale = model.param_cb("r")
    >>> model.maximum, np.isnan(bound).all(), np.isnan(scale).any()
    ('no finite maximum', np.True_, np.False_)
    """
    token = _AS_COMPUTED.set(True)
    try:
        yield
    finally:
        _AS_COMPUTED.reset(token)


def has_no_maximum(model: Any) -> bool:
    """Whether the rule acts on ``model``'s Wald bounds: its fit has no
    finite maximum, stopped at a limit short of it, or is at the end of a
    range, and nobody asked for them as computed."""
    fit = _fit_of(model)
    return (
        ran_off(fit) or bool(getattr(fit, "_at_an_end", ""))
    ) and not _AS_COMPUTED.get()


def ran_off(fit: Any) -> bool:
    """Whether ``fit`` ended at a limit of its family, where the curvature
    says nothing of the estimate: with no finite maximum, or short of one
    that is shown to exist."""
    return getattr(fit, "maximum", None) == "no finite maximum" or bool(
        getattr(fit, "_stopped_short", "")
    )


def _fit_of(model: Any) -> Any:
    """The fit whose maximum is asked for: ``model``, or the one that it was
    made from and holds as ``model`` (a life at a usage, adjusted curves)."""
    if hasattr(model, "maximum"):
        return model
    return getattr(model, "model", model)


def wald_needs_a_maximum(method: F, default: str = "wald") -> F:
    """A decorator of a bound method: its Wald bounds are ``nan``, with one
    warning, where the fit has no finite maximum, but for those that the model
    says do not depend on what ran off (see the module's words).

    The bound is asked for as ever, so that what it refuses it refuses here
    too, and the answer has its usual shape. ``default`` is the kind of bound
    that the method gives for ``method=None``, where it is not the Wald one
    (:func:`wald_by_name_needs_a_maximum`).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.wald_maximum import wald_needs_a_maximum
    >>> class Fit:
    ...     maximum = "not proven"
    ...
    ...     @wald_needs_a_maximum
    ...     def cb(self, x, method="wald"):
    ...         return np.array([[0.2, 0.6]] * len(x))
    >>> fit = Fit()
    >>> fit.cb([1.0]).tolist()
    [[0.2, 0.6]]
    >>> fit.maximum = "no finite maximum"
    >>> fit.cb([1.0], method="lr").tolist()
    [[0.2, 0.6]]
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     fit.cb([1.0]).tolist()
    [[nan, nan]]
    >>> len(caught)
    1
    """
    signature = inspect.signature(method)
    name = method.__name__
    # (the options that a method hands on to another by ``**kwargs``)
    handed = [
        p.name
        for p in signature.parameters.values()
        if p.kind is p.VAR_KEYWORD
    ]
    one_kind = "method" not in signature.parameters and not handed

    @functools.wraps(method)
    def bound(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not has_no_maximum(self):
            with asking(signature, name, (self, *args), kwargs):
                return method(self, *args, **kwargs)
        try:
            given = signature.bind(self, *args, **kwargs)
        except TypeError:
            return method(self, *args, **kwargs)  # (which says what is wrong)
        given.apply_defaults()
        asked = dict(given.arguments)
        for options in handed:
            asked.update(asked.pop(options, {}))
        if not _is_wald(asked.get("method", "wald"), default):
            with wald_as_computed():
                stays = _stays(self, name, asked)
            with asking(signature, name, (self, *args), kwargs):
                if stays is True:
                    return method(self, *args, **kwargs)
                with _no_wald_advised():
                    return method(self, *args, **kwargs)
        with wald_as_computed():
            stays = _stays(self, name, asked)
            with taking_the_limit(stays is not False):
                if stays is True:
                    return method(self, *args, **kwargs)
                with collecting_warnings() as own, np.errstate(all="ignore"):
                    out = method(self, *args, **kwargs)
        out, lost, rows = _without(out, stays)
        if lost:
            _warn(self, name, asked, lost, rows, own, one_kind)
        return out

    # (what ``conformance/test_wald_without_maximum.py`` looks for)
    bound._needs_a_maximum = True  # type: ignore[attr-defined]
    return not_a_caller(bound)


def wald_by_name_needs_a_maximum(method: F) -> F:
    """:func:`wald_needs_a_maximum` for a bound method that gives a Wald
    bound only where it is asked for by name (``method="wald"``)."""
    return wald_needs_a_maximum(method, default="")


def _is_wald(method: Any, default: str) -> bool:
    """Whether ``method=`` asks for the Wald bound, by name or as the
    ``default``. (A method without the argument has the one kind.)"""
    method = default if method is None else method
    return isinstance(method, str) and method.lower() == "wald"


#: Whether the bound being worked out is of a fit whose Wald one is ``nan``
_WALD_IS_NAN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_wald_is_nan", default=False
)


def wald_is_nan() -> bool:
    """Whether a warning of the bound being worked out has no Wald bound to
    name: that of this fit is ``nan``."""
    return _WALD_IS_NAN.get()


#: What the other bounds say of a side they cannot find, wrongly here.
_WALD_INSTEAD = " method='wald' gives a bound in its place."


class _no_wald_advised:
    """Give the warnings of another kind of bound without the advice to take
    the Wald one, which is ``nan``. (A class, as a generator's end is called
    from ``contextlib``, whose line the warnings would name.)"""

    def __enter__(self) -> None:
        self._token = _WALD_IS_NAN.set(True)
        self._collecting = collecting_warnings()
        self._caught = self._collecting.__enter__()

    def __exit__(self, *raised: Any) -> None:
        self._collecting.__exit__(*raised)
        _WALD_IS_NAN.reset(self._token)
        for found in self._caught:
            text = str(found.message)
            told: Any = found.message
            if _WALD_INSTEAD in text:
                told = text.replace(_WALD_INSTEAD, "")
            warnings.warn(told, found.category, stacklevel=caller_stacklevel())


def _stays(model: Any, name: str, asked: dict) -> Any:
    """What the model says of the bounds asked for (``_wald_that_stays``)."""
    says = getattr(model, "_wald_that_stays", None)
    if says is None:
        return False
    stays = np.asarray(says(name, asked), dtype=bool)
    return bool(stays.all()) if stays.all() or not stays.any() else stays


def stays_in_every_part(parts: Iterable[Any], name: str, given: dict) -> Any:
    """``_wald_that_stays`` for a function of every one of a model's
    ``parts``, each with a fit of its own: what stays in each that has no
    finite maximum."""
    out: Any = True
    for part in parts:
        if ran_off(part):
            out = np.logical_and(out, _stays(part, name, given))
    return out


#: What an interval's result holds that comes from the curvature
_FROM_IT = ("se", "lower", "upper", "p_value")


def _without(out: Any, stays: Any) -> tuple[Any, int, int]:
    """``out`` with ``nan`` in the rows that do not stay, and how many of
    how many those are. Of a result that has an estimate beside its interval
    (``rmst``), what comes from the curvature alone (``_FROM_IT``)."""
    if isinstance(out, dict) and "lower" in out and "upper" in out:
        found = {k: _without(out[k], stays) for k in _FROM_IT if k in out}
        kept = {k: part[0] for k, part in found.items()}
        return {**out, **kept}, found["lower"][1], found["lower"][2]
    if isinstance(out, dict):
        parts = {k: _without(v, stays) for k, v in out.items()}
        return (
            {k: part[0] for k, part in parts.items()},
            max((part[1] for part in parts.values()), default=0),
            max((part[2] for part in parts.values()), default=0),
        )
    if hasattr(out, "iloc"):  # (a table of bounds)
        frame = out.astype(float)
        frame.iloc[:] = _without(frame.to_numpy(), stays)[0]
        return frame, len(frame), len(frame)
    values = np.array(out, dtype=float)
    if values.size == 0:
        return out, 0, 0
    if stays is False:
        values[...] = np.nan
        rows = values.shape[0] if values.ndim > 1 else 1
        return (values if np.ndim(out) else float("nan")), rows, rows
    values[~stays] = np.nan
    return values, int((~stays).sum()), int(stays.size)


def _ways(model: Any, name: str, asked: dict, one_kind: bool) -> str:
    """The bounds that answer in place of the Wald one, in words. A method
    that has the ``one_kind`` has none, but for those of its ``*_cb``."""
    says = getattr(model, "_ways_without_wald", None)
    if says is None:
        return ""
    if not one_kind:
        return says(name, asked)
    twin = f"{name}_cb"
    ways = says(twin, asked) if hasattr(model, twin) else ""
    return f"{twin} with {ways}" if ways else ""


def _warn(
    model: Any,
    name: str,
    asked: dict,
    lost: int,
    rows: int,
    own: list,
    one_kind: bool,
) -> None:
    """The one warning of the bounds that are ``nan``. Where the model has no
    other bound to name and its ``own`` warnings say why there is none, the
    first that does is it."""
    said = getattr(_fit_of(model), "_no_maximum_said", None)
    ways = _ways(model, name, asked, one_kind)
    says = [w for w in own if "nan is returned" in str(w.message)]
    if says and not ways and said is None:
        warnings.warn(
            says[0].message,
            says[0].category,
            stacklevel=caller_stacklevel(),
        )
        return
    if isinstance(asked.get("name"), str):
        name = f"{name}({asked['name']!r})"
    where = f" at {lost} of {rows} points" if lost < rows else ""
    advice = f" Use {ways} for this bound." if ways else ""
    if said is not None:
        advice += f" The advice of the fit: {said}."
    end = getattr(_fit_of(model), "_at_an_end", "")
    why = "the likelihood of this fit has no finite maximum"
    if getattr(_fit_of(model), "_stopped_short", ""):
        why = "this fit did not reach the maximum of its likelihood"
    why += (
        " (as its fit warned), and a Wald bound comes from the curvature at "
        "one."
    )
    if end:
        why = (
            f"the maximum of the likelihood is at {end}, the end of its "
            "range, where it has no curvature for a Wald bound to come from."
        )
    if end and name in _GIVEN_SURVIVAL:
        advice = (
            f" By any other method it is nan too: at {end} no unit outlives "
            "the first possible value, and this is a bound on one that did."
        )
    warnings.warn(
        f"The Wald bound of {name} is nan{where}: {why}{advice}",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
