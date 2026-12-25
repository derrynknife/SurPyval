"""Which models take each letter of the data model, in one table.

A fit takes the letters it can use and refuses the rest, naming a model
that takes them (principle 1). The refusals are made in many places -- a
keyword a ``fit`` does not have, a ``SurpyvalData`` holding what it cannot
take, a censoring code its likelihood has no term for -- and each reads the
model to name from :data:`WAYS` here, so that the same data gets the same
answer from every model of a kind.

``conformance/test_data_forms.py`` gives every registered model each letter
and checks both halves: that the refusal names a model, and that the model
it names does take the letter.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Collection, Iterable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

#: What each letter is, for a refusal of it.
MEANING: dict[str, str] = {
    "c": "censoring flags",
    "n": "counts",
    "t": "truncation windows",
    "tl": "left truncation, late entry",
    "tr": "right truncation",
    "xl": "the lower end of a range",
    "xr": "the upper end of a range",
    "e": "event types",
    "i": "unit ids",
    "s": "states",
    "state": "states",
    "a": "terminal flags",
    "Z": "covariates",
}

#: The entry of :data:`WAYS` that answers each letter.
_FORM = {"xl": "range", "xr": "range", "state": "s"}

_PAIR = "an interval as a pair [left, right] in x"
_CODES = f"left- and interval-censored times (c = -1 and 2), {_PAIR}"
_COUNTS = (
    "counts of events before a time or in an interval (c = -1 and 2, with "
    f"n), {_PAIR}"
)
_RANGES = "ranges xl and xr, or pairs [left, right] in x"
_INTENSITY = "CrowAMSAA, HPP and the other intensity models"
_PROPORTIONAL = "ProportionalIntensityNHPP and ProportionalIntensityHPP"
_LIVES = "Weibull and the other distributions"

#: Kind of model -> form of data -> the sentence saying who takes it. A
#: form a kind has no entry for is answered by the kind it is a case of
#: (:data:`_CASE_OF`). The forms are the letters, ``"range"`` (``xl`` and
#: ``xr``) and ``"inspected"`` (the codes -1 and 2).
WAYS: dict[str, dict[str, str]] = {
    "lifetime": {
        "c": f"{_LIVES}, KaplanMeier and Turnbull take censored times.",
        "inspected": (
            f"{_LIVES} (by maximum likelihood) and Turnbull take {_CODES}."
        ),
        "range": f"{_LIVES} and Turnbull take ranges xl and xr.",
        "n": f"{_LIVES} and KaplanMeier take counts n.",
        "tl": (
            f"{_LIVES}, KaplanMeier and Turnbull take left truncation (tl)."
        ),
        "tr": (
            f"{_LIVES} (by maximum likelihood) and Turnbull take right "
            "truncation (tr)."
        ),
        "e": "CompetingRisks and ParametricCompetingRisks take event types.",
        "i": (
            "Give each unit one row. Repeated events of a unit are for the "
            "recurrent models, such as CrowAMSAA and NonParametricCounting, "
            "which take i."
        ),
        "s": "MultiState and ParametricMultiState take states.",
        "a": (
            "Terminal flags are held by a SurpyvalData with unit ids, "
            "SurpyvalData(x, c, i=i, a=a), which JointFrailty takes."
        ),
        "Z": "WeibullPH, WeibullAFT and CoxPH take covariates.",
    },
    "regression": {
        "c": "WeibullPH, WeibullAFT and CoxPH take censored times.",
        "inspected": (
            f"WeibullPH, WeibullAFT and IntervalCoxPH take {_CODES}."
        ),
        "range": f"WeibullPH, WeibullAFT and IntervalCoxPH take {_RANGES}.",
        "n": "WeibullPH, WeibullAFT and CoxPH take counts n.",
        "tl": "WeibullPH, WeibullAFT and CoxPH take left truncation (tl).",
        "tr": "WeibullPH, WeibullAFT and CoxPH take right truncation (tr).",
        "e": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take event types with "
            "covariates."
        ),
        "i": (
            "Give each unit one row. Stretches of a unit with its "
            "covariates fixed in each are for CoxPH.fit_tvc and "
            "WeibullPH.fit_tvc, and repeated events for AndersenGill and "
            "ProportionalIntensityNHPP, which take i."
        ),
        "s": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take states with covariates."
        ),
    },
    "frailty": {
        "inspected": (
            "No frailty fit takes them. Without the frailty, WeibullPH, "
            f"WeibullAFT and IntervalCoxPH take {_CODES}."
        ),
        "range": (
            "No frailty fit takes an interval. Without the frailty, "
            f"WeibullPH, WeibullAFT and IntervalCoxPH take {_RANGES}."
        ),
        "tl": (
            "CoxMixedEffects takes left truncation (tl) with random effects "
            "by group."
        ),
        "tr": (
            "No frailty fit takes it. Without the frailty, WeibullPH, "
            "WeibullAFT and CoxPH take right truncation (tr)."
        ),
    },
    "relative": {
        form: f"No relative survival fit takes {what}. Without a rate table, "
        for form, what in (
            ("inspected", "them"),
            ("range", "a range"),
            ("tl", "it"),
            ("tr", "it"),
        )
    }
    | {"Z": "ExcessHazard takes covariates with a rate table."},
    "degradation": {
        "c": (
            "DestructiveDegradation takes readings censored at the limit of "
            f"a gauge. {_LIVES} take censored times."
        ),
        "i": (
            "DegradationAnalysis, WienerProcess and GammaProcess take "
            "several readings of a unit, by i."
        ),
        "Z": (
            "DegradationAnalysis, WienerProcess and GammaProcess take each "
            "unit's stress as Z."
        ),
    },
    "copula": {
        **dict.fromkeys(
            ("tl", "tr", "t"),
            "Clayton, Frank and the other copulas of two series take "
            "truncation as t, of shape (rows, 2, 2): the window [tl, tr] of "
            "each row and series.",
        ),
        "inspected": (
            "Clayton, Frank and the other copulas, with parametric margins, "
            "take left- and interval-censored times (c = -1 and 2), an "
            "interval as xl and xr."
        ),
        "range": (
            "Clayton, Frank and the other copulas, with parametric margins, "
            "take ranges xl and xr."
        ),
        "Z": (
            "No copula takes covariates. WeibullFrailty and CoxFrailty take "
            "them, each lifetime a row and the lifetimes of a unit one "
            "group."
        ),
    },
    "causes": {
        "inspected": (
            f"CompetingRisks and ParametricCompetingRisks take {_CODES}."
        ),
        "range": (
            "CompetingRisks and ParametricCompetingRisks take ranges xl and "
            "xr."
        ),
        "tl": (
            "CompetingRisks and ParametricCompetingRisks take left "
            "truncation (tl)."
        ),
        "tr": (
            "No competing risks fit without covariates takes it. With "
            "covariates CoxPH does: fit(x, Z, c=c, e=e, tr=tr)."
        ),
        "Z": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take covariates with the "
            "event types."
        ),
    },
    "causes-regression": {
        "inspected": (
            "With event types and covariates CoxPH takes "
            f"{_CODES}: fit(x, Z, c=c, e=e)."
        ),
        "range": (
            "With event types and covariates CoxPH takes ranges: "
            "fit(Z=Z, xl=xl, xr=xr, c=c, e=e)."
        ),
        "tl": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take left truncation (tl)."
        ),
        "tr": (
            "With event types and covariates CoxPH takes right truncation: "
            "fit(x, Z, c=c, e=e, tr=tr)."
        ),
    },
    "recurrent": {
        "c": (
            f"{_INTENSITY} take the end of an item's observation (c = 1) and "
            "counts in an interval (c = 2)."
        ),
        "inspected": f"{_INTENSITY} take {_COUNTS}.",
        "range": (
            f"{_INTENSITY} take the ends of the interval of a count (c = 2) "
            "as xl and xr."
        ),
        "n": f"{_INTENSITY} take counts n of events in an interval (c = 2).",
        "tl": (
            f"{_INTENSITY}, and NonParametricCounting, take left truncation "
            "(tl)."
        ),
        "tr": (
            f"{_INTENSITY}, by maximum likelihood, take right truncation "
            "(tr)."
        ),
        "e": "CauseSpecificMCF and CauseSpecificNHPP take event types.",
        "i": (
            "NonParametricCounting, GoelOkumoto and the other intensity "
            "models take several units, by i."
        ),
        "Z": (f"{_PROPORTIONAL} take covariates, and so does AndersenGill."),
    },
    "recurrent-regression": {
        "c": (
            f"{_PROPORTIONAL} take the end of an item's observation (c = 1) "
            "and counts in an interval (c = 2)."
        ),
        "inspected": f"{_PROPORTIONAL} take {_COUNTS}.",
        "range": (
            f"{_PROPORTIONAL} take the ends of the interval of a count "
            "(c = 2) as xl and xr."
        ),
        "n": (
            f"{_PROPORTIONAL} take counts n of events in an interval "
            "(c = 2)."
        ),
        "tl": f"{_PROPORTIONAL} take left truncation (tl).",
        "tr": f"{_PROPORTIONAL} take right truncation (tr).",
        "e": (
            "CauseSpecificProportionalIntensity and "
            "CauseSpecificAndersenGill take event types."
        ),
        "s": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take states with covariates."
        ),
    },
    "recurrent-causes": {
        "inspected": (
            "No cause-specific recurrent model takes them. Fitted to the "
            f"events of one type at a time, {_INTENSITY} take {_COUNTS}."
        ),
        "tl": (
            "CauseSpecificMCF and CauseSpecificNHPP take left truncation "
            "(tl)."
        ),
        "tr": (
            "No cause-specific recurrent model takes it. Fitted to the "
            f"events of every type together, {_INTENSITY} take right "
            "truncation (tr)."
        ),
        "Z": (
            "CauseSpecificProportionalIntensity and "
            "CauseSpecificAndersenGill take covariates with the event types."
        ),
    },
    "recurrent-causes-regression": {
        "inspected": (
            "No cause-specific recurrent model takes them. Fitted to the "
            f"events of one type at a time, {_PROPORTIONAL} take {_COUNTS}."
        ),
        "tl": (
            "CauseSpecificProportionalIntensity takes left truncation (tl)."
        ),
        "tr": (
            "No cause-specific recurrent model takes it. Fitted to the "
            f"events of every type together, {_PROPORTIONAL} take right "
            "truncation (tr)."
        ),
    },
    "states": {
        "c": (
            "The state entered, e, says it: blank where the unit was still "
            "in its state at x. ParametricMultiState takes a move found "
            "between two looks as a pair [left, right] in x."
        ),
        "range": (
            "ParametricMultiState takes a move found between two looks, the "
            "looks as xl and xr."
        ),
        "tr": (
            "ParametricMultiState takes right truncation: tr, with the "
            "units i and the state reached that puts a unit in the data."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
        "Z": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take covariates."
        ),
    },
    "states-regression": {
        "c": (
            "The state entered, e, says it: blank where the unit was still "
            "in its state at x. ParametricMultiStateRegression takes a move "
            "found between two looks as a pair [left, right] in x."
        ),
        "range": (
            "ParametricMultiStateRegression takes a move found between two "
            "looks, the looks as xl and xr."
        ),
        "tr": (
            "ParametricMultiStateRegression takes right truncation: tr, "
            "with the units i and the state reached that puts a unit in the "
            "data."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
    },
    "panel": {
        "c": (
            "A panel fit reads the state seen at each visit. MultiState and "
            "ParametricMultiState take stays in states, a stay not yet over "
            "with its e blank."
        ),
        "range": (
            "A panel fit reads the state seen at each visit. "
            "ParametricMultiState takes a move found between two looks, the "
            "looks as xl and xr."
        ),
        **{
            form: (
                "A panel fit reads the state seen at each visit of a unit. "
                f"MultiState and ParametricMultiState take {what} of stays "
                "in states."
            )
            for form, what in (
                ("n", "counts n"),
                ("tl", "the start tl"),
                ("e", "the state entered e"),
            )
        },
        "tr": (
            "A panel fit reads the state seen at each visit. "
            "ParametricMultiState takes right truncation (tr) of stays in "
            "states."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
        "Z": (
            "PanelMultiStateRegression and "
            "ParametricPanelMultiStateRegression take covariates."
        ),
    },
}

#: The kind whose sentences answer for what a kind has none of its own.
_CASE_OF = {
    "regression": "lifetime",
    "frailty": "regression",
    "relative": "lifetime",
    "relative-regression": "relative",
    "degradation": "lifetime",
    "copula": "lifetime",
    "causes": "lifetime",
    "causes-regression": "regression",
    "recurrent": "lifetime",
    "recurrent-regression": "recurrent",
    "recurrent-causes": "recurrent",
    "recurrent-causes-regression": "recurrent-regression",
    "states": "lifetime",
    "states-regression": "states",
    "panel": "states",
}


def kind_of(names: Collection[str]) -> str:
    """The kind of model a fit taking the arguments ``names`` is of, a key
    of :data:`WAYS`.

    Examples
    --------
    >>> from surpyval.utils.who_takes import kind_of
    >>> kind_of({"x", "c", "n"}), kind_of({"x", "Z", "c", "n"})
    ('lifetime', 'regression')
    >>> kind_of({"x", "i", "c", "n", "Z", "e"})
    'recurrent-causes-regression'
    """
    has = set(names).__contains__
    if has("obstype"):
        return "panel"
    if has("state"):
        return "states-regression" if has("Z") else "states"
    if has("y"):
        return "degradation"
    if has("rate_table"):
        return "relative-regression" if has("Z") else "relative"
    if has("margins") or has("common_censoring"):
        return "copula"
    if has("markers"):
        return "regression"
    if has("i") or has("gaps"):
        return (
            "recurrent"
            + ("-causes" if has("e") else "")
            + ("-regression" if has("Z") else "")
        )
    if has("groups") or has("random_effects"):
        return "frailty"
    if has("e") and not has("tr"):
        # (a tree or CoxPH may be given causes, and takes tr)
        return "causes-regression" if has("Z") else "causes"
    return "regression" if has("Z") else "lifetime"


def who_takes(form: str, kind: str = "lifetime") -> str:
    """The sentence saying which models take ``form`` -- a letter of the
    data model, ``"range"`` (``xl`` and ``xr``) or ``"inspected"`` (the
    codes -1 and 2) -- for data that a model of ``kind`` was given.

    Examples
    --------
    >>> from surpyval.utils.who_takes import who_takes
    >>> who_takes("tl", "frailty")
    'CoxMixedEffects takes left truncation (tl) with random effects by \
group.'
    """
    form = _FORM.get(form, form)
    if kind in ("relative", "relative-regression") and form != "Z":
        # Said of the same data without the rate table
        rest = who_takes(
            form, "regression" if kind.endswith("regression") else "lifetime"
        )
        return WAYS["relative"].get(form, "") + rest
    at: str | None = kind
    while at is not None:
        if form in WAYS.get(at, {}):
            return WAYS[at][form]
        at = _CASE_OF.get(at)
    if form == "t":
        return _joined(who_takes("tl", kind), who_takes("tr", kind))
    raise KeyError(form)


def _joined(*sentences: str) -> str:
    """The sentences, each said once."""
    return " ".join(dict.fromkeys(sentences))


def _ways(given: Iterable[str], names: Collection[str]) -> str:
    """What to do with the letters ``given`` to a fit that takes the
    arguments ``names`` and none of them."""
    kind = kind_of(names)
    out = []
    for letter in given:
        if letter == "t" and "tl" in names:
            # The fit takes the window's sides by themselves
            out.append(
                "Give the columns of t as tl and tr."
                if "tr" in names
                else "Give the left column of t as tl. "
                + who_takes("tr", kind)
            )
        elif letter in ("tl", "tr") and "t" in names and kind != "copula":
            out.append(
                "Give tl and tr as the two columns of t, of shape (rows, 2)."
            )
        else:
            out.append(who_takes(letter, kind))
    return _joined(*out)


def _public_name(owner: Any, qualname: str) -> str:
    """How a user writes the fitter ``owner`` (a fitter, or its class)
    whose method is ``qualname``."""
    if owner is None or not hasattr(owner, "fit"):
        return (qualname.rsplit(".", 1)[0] or "This model").rstrip("_")
    cls = owner if isinstance(owner, type) else type(owner)
    name = cls.__name__.strip("_")
    if name.endswith(("Fitter", "Regression")):
        # A class behind several public fitters: the instance's name says
        # which of them this is
        given = getattr(owner, "name", None)
        if isinstance(given, str) and given.isidentifier():
            return given
    return name


def _keywords(method: Callable[..., Any]) -> dict[str, str]:
    """The keywords that name a letter of the data model and that
    ``method`` (a ``fit``, a ``fit_bayes`` or the ``_from_df`` form of one)
    does not have, with the letter each names."""
    signature = inspect.signature(method)
    params = signature.parameters
    any_keyword = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    out = {}
    if method.__name__ in ("fit", "fit_bayes"):
        if any_keyword and method.__name__ == "fit":
            return {}
        out = {letter: letter for letter in MEANING}
    elif method.__name__ in ("fit_from_df", "fit_bayes_from_df"):
        out = {f"{letter}_col": letter for letter in MEANING}
        out |= {f"{letter}_cols": letter for letter in MEANING}
        del out["Z_col"]  # (covariates are named by Z_cols)
    return {k: letter for k, letter in out.items() if k not in params}


def _letters_taken(method: Callable[..., Any], owner: Any) -> set[str]:
    """The arguments of the ``fit`` that ``method`` is, or is the
    DataFrame form of."""
    names = set(inspect.signature(method).parameters)
    if method.__name__.endswith("_from_df"):
        fit = getattr(owner, method.__name__.removesuffix("_from_df"), None)
        try:
            names |= set(inspect.signature(fit).parameters)  # type: ignore
        except (TypeError, ValueError):
            pass
        if getattr(fit, "_ranges_are_pairs", False):
            # (which a fit that takes no interval is given too)
            names -= {"xl", "xr"}
    return names


#: Arguments of the fits whose ``x`` is no time of an event, or holds two.
_NO_RANGE = frozenset({"y", "obstype", "margins", "common_censoring"})


def takes_ranges(method: F) -> F:
    """Give a ``fit`` or ``fit_bayes`` whose times are ``x`` and that has
    no ``xl`` and ``xr`` the two as keywords: the ends of each row's range,
    another spelling of ``x = [[left, right], ...]``, and read as it is
    (``left == right`` is an exact time, an infinite end a time censored on
    that side). A fit that takes no interval refuses one as it refuses the
    pair. With ``x`` too, each row is a time in ``x`` or a range (the other
    blank), as :func:`~surpyval.utils.data_formats.exact_or_range` reads
    them. Any other method is returned as it is."""
    if method.__name__ not in ("fit", "fit_bayes", "_fit_penalised"):
        return method
    signature = inspect.signature(method)
    names = signature.parameters
    if (
        "x" not in names
        or not {"c", "state"} & set(names)
        or {"xl", "xr"} & set(names)
        or _NO_RANGE & set(names)
    ):
        return method

    @functools.wraps(method)
    def wrapper(*args: Any, xl: Any = None, xr: Any = None, **kw: Any) -> Any:
        if xl is None and xr is None:
            return method(*args, **kw)
        from surpyval.utils.data_formats import ranges_as_pairs

        bound = signature.bind_partial(*args, **kw)
        given = bound.arguments
        x, c = ranges_as_pairs(given.get("x"), xl, xr, given.get("c"))
        given["x"] = x
        if c is not None:
            given["c"] = c
        return method(*bound.args, **bound.kwargs)

    params = list(names.values())
    at = len(params)
    if params[-1].kind is inspect.Parameter.VAR_KEYWORD:
        at -= 1
    params[at:at] = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
        for name in ("xl", "xr")
    ]
    setattr(wrapper, "__signature__", signature.replace(parameters=params))
    setattr(wrapper, "_ranges_are_pairs", True)
    return wrapper  # type: ignore[return-value]


def refuse_other_letters(
    method: Callable[..., Any], answered: Collection[str] = ()
) -> Callable[[tuple, dict], None]:
    """A check of the arguments given to ``method``: a keyword that names
    a letter of the data model the method does not take is refused with a
    ``ValueError`` naming it and the models that take it, in place of
    Python's ``TypeError`` for an unknown keyword (principle 1).
    ``answered`` are the letters the method refuses itself."""
    known = {
        k: letter
        for k, letter in _keywords(method).items()
        if letter not in answered
    }

    def check(args: tuple, kwargs: dict) -> None:
        given = [k for k in known if kwargs.get(k) is not None]
        if not given:
            return
        owner = args[0] if args else None
        names = _letters_taken(method, owner)
        fit = method.__name__.removesuffix("_from_df")
        where = _public_name(owner, method.__qualname__)
        letters = [known[k] for k in given]
        said = ", ".join(
            f"{k} ({MEANING[letter]})" for k, letter in zip(given, letters)
        )
        message = f"{where}.{method.__name__} does not take {said}. "
        taken = [letter for letter in letters if letter in names]
        if method.__name__.endswith("_from_df") and taken == letters:
            message += (
                f"{where}.{fit} does: give it the columns as arrays, "
                f"{taken[0]}=df[...]."
            )
        else:
            if fit == "fit_bayes":
                message += "By their fit: "
            elif method.__name__ != fit and {"xl", "xr"} & set(letters):
                message += "By fit, from arrays: "
            message += _ways(
                [letter for letter in letters if letter not in names]
                or letters,
                names,
            )
        raise ValueError(message)

    return check


def refuses_other_letters(*answered: str) -> Callable[[F], F]:
    """A decorator applying :func:`refuse_other_letters` to a ``fit`` that
    has not the :func:`~surpyval.utils.units.takes_unit` wrapper, which
    applies it too. ``answered`` are the letters the method refuses
    itself, with an answer of its own."""

    def decorate(method: F) -> F:
        method = takes_ranges(method)
        check = refuse_other_letters(method, answered)
        weightless = method.__name__ == "fit" and not {
            "w",
            "kwargs",
            "options",
        } & set(inspect.signature(method).parameters)

        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            check(args, kwargs)
            if weightless and "w" in kwargs:
                from surpyval.utils.weights import refuse_unsupported_weights

                raise refuse_unsupported_weights(
                    args[0] if args else None, method.__qualname__
                )
            return method(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate
