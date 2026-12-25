"""
A penalty is an argument of ``fit``, not a method of its own.

A regression with a ridge, lasso or elastic-net penalty was fitted by a
twin of each fit (``fit_penalised``, ``fit_tvc_penalised``,
``fit_tvc_timeline_penalised``), and a Cox model with Firth's penalty by
``fit_firth``: ten fit methods on ``CoxPH`` alone, the data's shape times
its source times the penalty. Since v0.30 the penalty is an option of the
fit (Design Principles, principle 24): ``fit(..., penalizer=0.1,
l1_ratio=0.5)``, ``fit(..., firth=True)``.

:func:`penalty_argument` decorates a ``fit`` with those arguments. Without
them the fit is the fit it was; with them it is the penalised twin's,
called with every argument the caller gave, so a penalised call gives the
twin's model to the last digit. :func:`penalised_entry` declares the
twin's old public name, deprecated in v0.30 and removed in v0.31: using it
raises the ``AttributeError`` Python would, naming what to call.
:func:`penalty_from_df` gives a ``fit_from_df`` the penalty of its ``fit``.
"""

from __future__ import annotations

import functools
import inspect
import re
import textwrap
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, TypeVar

from surpyval.utils.removed_names import RemovedName, removed_message
from surpyval.utils.validation import ask_for_99_percent, warn_past_tested

F = TypeVar("F", bound=Callable[..., Any])

#: The penalty's arguments, each with its default (no penalty).
_PENALTY = {"penalizer": None, "l1_ratio": 0.0, "standardise": True}

#: The penalty given to a ``fit_from_df`` (:func:`penalty_from_df`), taken
#: by the ``fit`` it calls.
_FROM_DF: ContextVar[dict[str, Any] | None] = ContextVar(
    "surpyval_penalty_from_df", default=None
)

_FROM_DF_DOC = """
        penalizer, l1_ratio, standardise : optional
            A ridge, lasso or elastic-net penalty on the coefficients, as
            for :meth:`fit`; a ``penalizer`` with one value per column
            follows the order of the design's columns. Refused by a model
            whose ``fit`` takes no penalty.
        penalty_groups : dict, array_like or "terms", optional
            Columns penalised together (the group lasso), for a model whose
            ``fit`` has that penalty: ``{label: [columns]}`` by name. With
            a ``formula`` a term (``"C(supplier)"``) stands for all its
            columns, and the columns not named are grouped by their term, a
            category's together; ``"terms"`` groups every column so. Only
            with ``penalizer``.
"""

_DOC = """
        penalizer : float or array_like, optional
            A ridge, lasso or elastic-net penalty on the covariate
            coefficients, :math:`\\lambda`: one value, or one per column
            of ``Z`` (0 leaves a coefficient unpenalised). ``None`` (the
            default) fits without a penalty. Any other value, 0 included,
            gives the penalised fit (until v0.30 ``{twin}``), whose model
            predicts as any other but has no standard errors or bounds:
            penalised estimates are biased towards 0 by design.
        l1_ratio : float, optional
            The penalty's mix, :math:`a`, from 0 (ridge, the default) to 1
            (lasso). Only with ``penalizer``.
        standardise : bool, optional
            ``True`` (the default) penalises the coefficients of the
            covariates divided by their standard deviations, so the penalty
            does not depend on their units. Only with ``penalizer``. The
            penalised fit's own options (its optimality tolerance ``tol``,
            and where the unpenalised fit lacks them, its weights ``w``)
            are given beside ``penalizer`` by name.
"""

_GROUPS_DOC = """
        penalty_groups : array_like or dict, optional
            Groups of columns that enter the model or leave it together (the
            group lasso), such as the dummy columns of one categorical
            covariate: one label per column of ``Z`` (``None`` for a column
            on its own), or a dict of each group's name to its columns, by
            position or, with a DataFrame ``Z``, by name (columns left out
            are on their own; ``fit_from_df`` with a ``formula`` takes the
            names of its terms too). The lasso's part of the penalty is then
            :math:`\\lambda a \\sum_g \\sqrt{{p_g}} \\lVert\\gamma_g\\rVert`,
            with :math:`p_g` the columns of the group and
            :math:`\\lVert\\gamma_g\\rVert` the length of its coefficients.
            With ``standardise=True`` that length is the standard deviation
            of what the group adds to the linear predictor
            (:math:`\\operatorname{{sd}}(Z_g \\beta_g)`: the group is
            orthonormalised, not only each column scaled), so the fit does
            not depend on the reference level where the unpenalised one does
            not; with ``False`` it is that of
            the coefficients as they are. A group of one column is the
            lasso. Needs a ``penalizer``. Without an ``l1_ratio`` it is the
            group lasso alone (``l1_ratio=1``); one between 0 and 1 adds a
            ridge part.
"""

_FIRTH_DOC = """
        firth : bool, optional
            ``True`` fits with Firth's penalty (until v0.30 ``fit_firth``):
            half the log-determinant of the information added to the
            log-partial-likelihood, which removes the first-order bias of
            the estimates and gives finite coefficients under separation.
            Defaults to ``False``. With it, ``alpha_ci`` and ``profile`` set
            the level and the kind of the intervals it reports.
"""


def _given(value: Any, default: Any) -> bool:
    """Whether an argument was given a value other than its default."""
    if value is default:
        return False
    try:
        return bool(value != default)
    except (TypeError, ValueError):
        # an array compared element-wise
        return True


def _with_parameters(doc: str | None, extra: str) -> str | None:
    """``doc`` with ``extra`` added at the end of its Parameters section
    (before the section that follows it, or, without one, before Returns or
    Raises), or at the end; ``extra`` is indented as ``doc`` is, whose
    indentation Python 3.13 and later strips."""
    if not doc:
        return doc
    own = re.search(r"\n *Parameters\n *-{3,}", doc)
    sections = "Returns|Raises"
    if own is not None:
        sections += "|Warns|Notes|See Also|References|Examples"
    after = re.compile(rf"\n+( *)(?:{sections})\n *-{{3,}}")
    header = after.search(doc, own.end() if own is not None else 0)
    if header is None:
        margin = min((len(m) for m in re.findall(r"\n( *)\S", doc)), default=8)
        return doc + _indented(extra, margin)
    at = header.start()
    return doc[:at] + _indented(extra, len(header[1])).rstrip("\n") + doc[at:]


def _indented(text: str, margin: int) -> str:
    """``text`` moved to the left ``margin``, blank lines left empty."""
    lines = textwrap.dedent(text).split("\n")
    return "\n".join(" " * margin + v if v.strip() else "" for v in lines)


def penalty_from_df(fit_from_df: F) -> F:
    """
    Decorate a ``fit_from_df`` (or ``fit_tvc_from_df``,
    ``fit_tvc_timeline_from_df``) so that it takes its ``fit``'s penalty:
    ``penalizer``, ``l1_ratio``, ``standardise`` and ``penalty_groups``.

    They are handed to the ``fit`` it calls (:data:`_FROM_DF`), which knows
    the names of the design's columns and terms by then; the refusals are
    that fit's. The ``fit_from_df`` passes its own options on whether they
    were given or not, so the ones at their default are left out of a
    penalised call, as they are of a call of ``fit`` that does not name
    them. Put it outermost, above every other decorator but
    ``classmethod``.
    """
    signature = inspect.signature(fit_from_df)
    fit_name = fit_from_df.__name__.removesuffix("_from_df")
    defaults = {**_PENALTY, "penalty_groups": None}

    @functools.wraps(fit_from_df)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        given = {k: kwargs.pop(k) for k in defaults if k in kwargs}
        grouped = given.get("penalty_groups") is not None
        given = {
            k: v
            for k, v in given.items()
            # (an l1_ratio of 0 beside groups is asked for)
            if _given(v, defaults[k]) or (grouped and k == "l1_ratio")
        }
        if not given:
            return fit_from_df(*args, **kwargs)
        where = f"{_owner_name(args[0])}.{fit_from_df.__name__}"
        fit = getattr(args[0], fit_name)
        if "penalizer" not in inspect.signature(fit).parameters:
            raise ValueError(
                f"{where}: {', '.join(given)} cannot be given: this model "
                "is fitted without a penalty. Leave "
                + ("it" if len(given) == 1 else "them")
                + " out, or fit a model that takes one (CoxPH, or a "
                "parametric PH, AFT or PO model)."
            )
        if grouped:
            _check_groups_taken(where, getattr(fit, "_groups", False), True)
        token = _FROM_DF.set(given)
        try:
            return fit_from_df(*args, **kwargs)
        finally:
            _FROM_DF.reset(token)

    params = list(signature.parameters.values())
    variable = inspect.Parameter.VAR_KEYWORD
    wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[p for p in params if p.kind != variable]
        + [
            inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, default=v)
            for k, v in defaults.items()
        ]
        + [p for p in params if p.kind == variable]
    )
    if "Parameters\n" in (fit_from_df.__doc__ or ""):
        # (a docstring without the section describes them in its text)
        wrapper.__doc__ = _with_parameters(fit_from_df.__doc__, _FROM_DF_DOC)
    return wrapper  # type: ignore[return-value]


def penalty_argument(
    twin: str,
    firth: str | None = None,
    old_twin: str | None = None,
    groups: bool = False,
) -> Callable[[F], F]:
    """
    Decorate a ``fit`` (or ``fit_tvc``, ``fit_tvc_timeline``) so that it
    takes the penalty as arguments: ``penalizer``, ``l1_ratio`` and
    ``standardise`` (and, with ``firth``, Cox's ``firth``).

    Parameters
    ----------
    twin : str
        The private name of the penalised fit, ``"_fit_penalised"``.
    firth : str, optional
        The private name of the Firth-penalised fit, ``"_fit_firth"``.
    old_twin : str, optional
        The twin's old public name, for the documentation; ``twin``
        without its underscore by default.
    groups : bool, optional
        Whether the twin takes ``penalty_groups``; where it does not, giving
        one is refused by name.

    Notes
    -----
    Put it outermost, above every other decorator. Without a penalty the
    decorated fit is called with the arguments as given. With one, the
    twin is called with the arguments the caller gave, by name; an
    argument the twin does not take is refused, naming it, and so is an
    option only the twin takes (its ``tol``, its weights ``w``) given
    without a penalty.
    """
    old_name = old_twin or twin.lstrip("_")

    def decorate(fit: F) -> F:
        signature = inspect.signature(fit)
        names = list(signature.parameters)
        bound_method = names[0] in ("self", "cls")
        takes_any = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in signature.parameters.values()
        )

        def target_parameters(owner: Any, name: str) -> dict:
            return dict(inspect.signature(getattr(owner, name)).parameters)

        @functools.wraps(fit)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            owner = args[0] if bound_method else None
            passed = _FROM_DF.get()
            if passed is not None:
                # (a fit_from_df's penalty is for this fit, not for the
                # fits it makes)
                token = _FROM_DF.set(None)
                try:
                    return wrapper(
                        *args[: int(bound_method)],
                        **_named(signature, args, kwargs),
                        **passed,
                    )
                finally:
                    _FROM_DF.reset(token)
            if kwargs.get("penalty_groups") is not None:
                # (alone they ask for the group lasso; a ridge part is given)
                kwargs.setdefault("l1_ratio", 1.0)
            penalty = {k: kwargs.pop(k, v) for k, v in _PENALTY.items()}
            use_firth = bool(kwargs.pop("firth", False)) if firth else False
            penalty_groups = kwargs.pop("penalty_groups", None)
            penalised = penalty["penalizer"] is not None
            where = f"{_owner_name(owner)}.{fit.__name__}"
            if penalty_groups is not None:
                _check_groups_taken(where, groups, penalised)
                penalty["penalty_groups"] = penalty_groups
            if not penalised:
                for k in ("l1_ratio", "standardise"):
                    if _given(penalty[k], _PENALTY[k]):
                        raise ValueError(
                            f"{where}: {k} sets the penalty, which needs a "
                            "penalizer: give penalizer=... (0.1, say), or "
                            f"leave {k} out."
                        )
            if penalised and use_firth:
                raise ValueError(
                    f"{where}: firth=True is Firth's penalty, not a ridge, "
                    "lasso or elastic net: give one of firth and penalizer."
                )
            extra_names = set(kwargs) - set(names)
            if not penalised and not use_firth:
                if not extra_names or takes_any or owner is None:
                    return fit(*args, **kwargs)
                # The fit refuses what it does not take, in its own words
                # (a WeightedRefusal for w); a plain unexpected keyword is
                # told it is an option of the penalised fit.
                try:
                    return fit(*args, **kwargs)
                except TypeError as error:
                    hint = _only_with_penalty(
                        owner, sorted(extra_names), twin, firth
                    )
                    if "unexpected keyword" not in str(error) or not hint:
                        raise
                    raise TypeError(f"{error}{hint}") from None
            target = firth if use_firth else twin
            assert target is not None
            bound = signature.bind_partial(
                *args, **{k: v for k, v in kwargs.items() if k in names}
            )
            call = {
                k: v
                for k, v in bound.arguments.items()
                if k not in ("self", "cls")
            }
            call.update({k: kwargs[k] for k in extra_names})
            accepted = target_parameters(owner, target)
            refused = sorted(k for k in call if k not in accepted)
            if refused:
                kind = "firth=True" if use_firth else "a penalizer"
                raise ValueError(
                    f"{where}: {', '.join(refused)} cannot be given with "
                    f"{kind}: the penalised fit does not take "
                    + ("it" if len(refused) == 1 else "them")
                    + ". Leave "
                    + ("it" if len(refused) == 1 else "them")
                    + " out, or fit without the penalty."
                )
            if not use_firth:
                call.update(penalty)
            elif call.get("profile", True):
                # (Firth's intervals; here is where the user's call comes)
                level = call.get("alpha_ci", 0.05)
                warn_past_tested(level, "lr", instead=ask_for_99_percent)
            return getattr(owner, target)(**call)

        params = list(signature.parameters.values())
        keyword = inspect.Parameter.KEYWORD_ONLY
        kept = [p for p in params if p.kind != inspect.Parameter.VAR_KEYWORD]
        tail = [p for p in params if p.kind == inspect.Parameter.VAR_KEYWORD]
        added = [
            inspect.Parameter(k, keyword, default=v)
            for k, v in _PENALTY.items()
            if k not in signature.parameters
        ]
        if groups:
            added.append(
                inspect.Parameter("penalty_groups", keyword, default=None)
            )
        if firth:
            added.append(inspect.Parameter("firth", keyword, default=False))
        # keyword-only parameters come after the positional ones
        new_signature = signature.replace(parameters=kept + added + tail)
        wrapper.__signature__ = new_signature  # type: ignore[attr-defined]
        doc = _DOC.format(twin=old_name)
        doc += _GROUPS_DOC.format() if groups else ""
        wrapper._groups = groups  # type: ignore[attr-defined]
        doc += _FIRTH_DOC if firth else ""
        wrapper.__doc__ = _with_parameters(fit.__doc__, doc)
        return wrapper  # type: ignore[return-value]

    return decorate


def _check_groups_taken(where: str, taken: bool, penalised: bool) -> None:
    """Refuse ``penalty_groups`` where the fit does not take it, or without
    a ``penalizer``."""
    from ._group_penalty import CARRIED_BY

    if not taken:
        raise ValueError(
            f"{where} does not take penalty_groups: the group penalty is not "
            f"built for this model. {CARRIED_BY}. Here, leave penalty_groups "
            "out: penalizer and l1_ratio penalise each column on its own."
        )
    if not penalised:
        raise ValueError(
            f"{where}: penalty_groups sets the penalty, which needs a "
            "penalizer: give penalizer=... (0.1, say), or leave "
            "penalty_groups out."
        )


def _named(signature: inspect.Signature, args: tuple, kwargs: dict) -> dict:
    """The arguments of a call by name, without the ones at their
    default (and without ``self``)."""
    known = signature.parameters
    bound = signature.bind_partial(
        *args, **{k: v for k, v in kwargs.items() if k in known}
    )
    given = {
        k: v
        for k, v in bound.arguments.items()
        if k not in ("self", "cls") and _given(v, known[k].default)
    }
    return {**given, **{k: v for k, v in kwargs.items() if k not in known}}


def _owner_name(owner: Any) -> str:
    if owner is None:
        return "fit"
    if isinstance(owner, type):
        return owner.__name__.rstrip("_")
    repr_name = getattr(owner, "_repr_name", None)
    if callable(repr_name):
        try:
            return str(repr_name())
        except Exception:
            pass
    name = getattr(owner, "name", None)
    if isinstance(name, str) and name and " " not in name and "-" not in name:
        return name
    return type(owner).__name__.rstrip("_")


def _only_with_penalty(
    owner: Any, names: list[str], twin: str, firth: str | None
) -> str:
    """The end of the error for an option only a penalised fit takes."""
    for target in (twin, firth):
        if target is None:
            continue
        accepted = inspect.signature(getattr(owner, target)).parameters
        if all(n in accepted for n in names):
            what = "firth=True" if target == firth else "a penalizer"
            return f": {', '.join(names)} is taken only with {what}."
    return ""


def penalised_entry(new: str, advice: str) -> RemovedName:
    """
    The old public name of a penalised fit, now the private ``new``:
    ``fit_penalised`` and its kin, deprecated in v0.30 because the penalty
    is an argument of the fit, and removed in v0.31. Declare it on the
    class under the old name, ``fit_penalised = penalised_entry(
    "_fit_penalised", "call fit(..., penalizer=...)")``. Reading it raises
    an ``AttributeError`` that names the fitter as users write it and
    says what to call.
    """
    return _PenalisedEntry(advice, "0.31")


class _PenalisedEntry(RemovedName):
    """A :class:`RemovedName` that names the fitter as users write it
    (``WeibullPH``, not its class ``ProportionalHazardsFitter``)."""

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        owner = type(obj) if owner is None else owner
        who = _owner_name(owner if obj is None else obj)
        raise AttributeError(
            removed_message(
                f"{who} has no attribute {self.name!r}", self.entry
            )
        )


__all__ = ["penalty_argument", "penalty_from_df", "penalised_entry"]
