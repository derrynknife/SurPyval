"""The input checks the fitters share.

Internal: their behaviour is covered by the fitters' own documentation,
and they may change without notice.
"""

from __future__ import annotations

import reprlib
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.covariates import finite_covariate_mask
from surpyval.utils.data_formats import resolve_cr_censoring, xcnt_handler
from surpyval.utils.shapes import numeric_array

FG_BASELINE_OPTIONS = ["Nelson-Aalen", "Kaplan-Meier"]

# The sides a confidence bound can take, everywhere a ``bound`` is asked.
BOUNDS = ("two-sided", "lower", "upper")

# The functions a parametric model's ``cb`` bounds ('R' and 'F' are the
# aliases of 'sf' and 'ff').
CB_ON = ("sf", "R", "ff", "F", "Hf", "hf", "df")


def format_options(accepted: Any) -> str:
    """The values in ``accepted`` as a phrase, ``'a', 'b' or 'c'``, for
    the messages that list what an option or name takes.

    Examples
    --------
    >>> from surpyval.utils.validation import format_options
    >>> format_options(("two-sided", "lower", "upper"))
    "'two-sided', 'lower' or 'upper'"
    >>> format_options(("z",))
    "'z'"
    """
    shown = [repr(a) for a in accepted]
    if len(shown) < 2:
        return "".join(shown)
    return "{} or {}".format(", ".join(shown[:-1]), shown[-1])


def option_error(
    name: str, value: Any, accepted: Any, note: str | None = None
) -> ValueError:
    """The ``ValueError`` :func:`check_option` raises, for the code that
    finds an unknown value at the end of its own ``if``/``elif`` chain.

    Examples
    --------
    >>> from surpyval.utils.validation import option_error
    >>> option_error("scale", "logit", ("hazard", "odds", "normal"))
    ValueError("'scale' must be one of 'hazard', 'odds' or 'normal'; got 'logit'")
    """  # noqa: E501
    one_of = "" if len(accepted) == 1 else "one of "
    message = "'{}' must be {}{}; got {!r}".format(
        name, one_of, format_options(accepted), value
    )
    if (
        name == "method"
        and isinstance(value, str)
        and value.lower() == "bca"
        and "method='bca'" not in (note or "")
        and "has no BCa bound" not in (note or "")
    ):
        # The BCa interval, refused where it is not offered: saying where
        # it is, and what to use here (principles 2 and 22).
        note = (
            "This bound has no BCa interval: method='bca' is offered by "
            f"{BCA_OFFERED}. {_bca_use(tuple(accepted))}"
        )
    if note:
        message += ". " + note
    return ValueError(message)


def check_option(
    name: str, value: Any, accepted: Any, note: str | None = None
) -> None:
    """Refuse an option ``value`` that is not one of ``accepted``, with
    the one message every enumerated option uses (principles 2 and 21):
    ``'<name>' must be one of <accepted>; got <value>`` (``must be
    <accepted>`` when only one value is accepted), followed by ``note``
    when given (why a value is refused, or what to use instead).

    The options are strings, so anything that is not a string (an
    array, ``None``, a number) is refused too, rather than compared.

    Examples
    --------
    >>> from surpyval.utils.validation import BOUNDS, check_option
    >>> check_option("bound", "lower", BOUNDS)
    >>> check_option("bound", "both", BOUNDS)
    Traceback (most recent call last):
    ...
    ValueError: 'bound' must be one of 'two-sided', 'lower' or 'upper'; got 'both'
    >>> check_option("dist", "t", ("z",))
    Traceback (most recent call last):
    ...
    ValueError: 'dist' must be 'z'; got 't'
    """  # noqa: E501
    if not (isinstance(value, str) and value in accepted):
        raise option_error(name, value, accepted, note)


# The values every bound method's ``method=`` knows: a bound is a Wald
# (delta-method or normal-approximation) interval, a likelihood-ratio
# search, a bootstrap or an exact (closed-form) interval, and each method
# offers them or refuses them by name (:func:`check_bound_method`).
BOUND_METHODS = ("wald", "lr", "bootstrap", "exact")
#: The other names of ``"lr"``, as the parametric and regression models
#: have always taken them.
LR_ALIASES = ("likelihood", "likelihood-ratio", "profile")
#: Where ``method="bca"``, the BCa bootstrap interval, is offered: a
#: bound that does not offer it says so, and names these.
BCA_OFFERED = (
    "the bootstrap bounds of the parametric distributions (cb, "
    "cs_cb, param_cb, quantile_cb, mean_cb, mrl_cb, rmst_cb), of the "
    "parametric regressions (cb, param_cb, quantile_cb, the mean, "
    "restricted-mean "
    "and window bounds, cb_tvc), of the parametric recurrence models of "
    "several systems (param_cb, cif_cb, iif_cb, mtbf_cb, "
    "remaining_faults_cb) and of the renewal models' param_cb"
)


def _bca_use(offered: tuple) -> str:
    """What a refusal of ``method='bca'`` says to use: the bound's
    default (``offered[0]``), and its percentile bootstrap where it has
    that too."""
    first = offered[0]
    use = f"Use method={first!r}"
    if "bootstrap" in offered and first != "bootstrap":
        use += ", or method='bootstrap' for a percentile bootstrap interval"
    return use + "."


_BOUND_METHOD_NAMES = {
    "wald": "Wald",
    "lr": "likelihood-ratio",
    "bootstrap": "bootstrap",
    "exact": "exact",
}
#: Why ``method='parametric_bootstrap'`` is not there, where a method gives
#: no reason of its own: it is offered where the data are one series, with
#: no independent units for the case bootstrap (and alongside it on the
#: recurrent models of several systems).
PARAMETRIC_NOT_BUILT = (
    "the parametric bootstrap (data simulated from the fit and refitted) "
    "is not built for this bound"
)
# Why a bound is not there, where a method gives no reason of its own.
_NOT_BUILT = {
    "wald": "a variance of the estimate is not built for it",
    "lr": "a likelihood-ratio search is not built for it",
    "bootstrap": "a bootstrap is not built for it",
    "exact": "no closed-form (exact) interval is built for it",
}
#: Why an estimate with no parametric likelihood has no
#: likelihood-ratio bound.
NO_LIKELIHOOD = "the estimate is non-parametric, with no likelihood to profile"


def bound_owner(owner: Any) -> str:
    """The name a refusal gives the model whose bound method was called:
    ``owner`` itself where it is a string, the model's ``_bound_label``
    where it has one (the name the user fitted it by, where the class is
    shared or internal: ``KaplanMeier`` for a ``NonParametric``), and
    its class's name otherwise.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.validation import bound_owner
    >>> bound_owner(sp.KaplanMeier.fit([1.0, 2.0, 3.0]))
    'KaplanMeier'
    >>> bound_owner("Weibull")
    'Weibull'
    """
    if isinstance(owner, str):
        return owner
    label = getattr(owner, "_bound_label", None)
    if isinstance(label, str) and label:
        return label
    return type(owner).__name__.lstrip("_")


def canonical_bound_method(method: Any, offered: tuple[str, ...]) -> Any:
    """``method`` as ``offered`` spells it, by the one rule of every
    bound method: ``None`` is the default (the first offered), case does
    not matter, and ``'likelihood'``, ``'likelihood-ratio'`` and
    ``'profile'`` mean ``'lr'``. A value that is not offered comes back
    in lower case (``'lr'`` for its aliases), and one that is not a
    string as it is.

    Examples
    --------
    >>> from surpyval.utils.validation import canonical_bound_method
    >>> canonical_bound_method(None, ("wald", "lr"))
    'wald'
    >>> canonical_bound_method("Profile", ("wald", "lr"))
    'lr'
    >>> canonical_bound_method("Hall-Wellner", ("hall-wellner", "nair"))
    'hall-wellner'
    >>> canonical_bound_method("LR", ("wald",))
    'lr'
    >>> canonical_bound_method("lr", ("exact", "likelihood-ratio"))
    'likelihood-ratio'
    """
    if method is None:
        return offered[0]
    if not isinstance(method, str):
        return method
    asked = _bound_kind(method)
    for name in offered:
        if _bound_kind(name) == asked:
            return name
    return asked


def _bound_kind(name: str) -> str:
    """``name`` in lower case, ``'lr'`` for its aliases."""
    name = name.lower()
    return "lr" if name in LR_ALIASES else name


def refuse_unused_bootstrap_options(
    n_boot: Any, random_state: Any, method: Any
) -> None:
    """Refuse ``n_boot`` and ``random_state`` given to a bound whose
    ``method`` draws no bootstrap, rather than ignore them.

    Examples
    --------
    >>> from surpyval.utils.validation import (
    ...     refuse_unused_bootstrap_options,
    ... )
    >>> refuse_unused_bootstrap_options(None, None, "wald")
    >>> refuse_unused_bootstrap_options(100, None, "wald")
    Traceback (most recent call last):
    ...
    ValueError: n_boot is for method='bootstrap' (the number of resamples, and their seed); method='wald' draws none. Leave it out, or pass method='bootstrap'.
    """  # noqa: E501
    given = [
        name
        for name, value in (("n_boot", n_boot), ("random_state", random_state))
        if value is not None
    ]
    if given:
        one = len(given) == 1
        raise ValueError(
            f"{' and '.join(given)} {'is' if one else 'are'} for "
            "method='bootstrap' (the number of resamples, and their seed); "
            f"method={method!r} draws none. Leave {'it' if one else 'them'} "
            "out, or pass method='bootstrap'."
        )


def check_bound_method(
    owner: Any,
    name: str,
    method: Any,
    offered: tuple[str, ...] = ("wald",),
    *,
    wald: str | tuple[str, str] | None = None,
    lr: str | tuple[str, str] | None = None,
    bootstrap: str | tuple[str, str] | None = None,
    exact: str | tuple[str, str] | None = None,
    bca: str | tuple[str, str] | None = None,
    parametric_bootstrap: str | tuple[str, str] | None = None,
) -> str:
    """The check of a bound method's ``method``: is it one the method
    offers? Returns it as ``offered`` spells it.

    Every bound method takes ``method=``, and each of ``'wald'``,
    ``'lr'``, ``'bootstrap'`` and ``'exact'`` (:data:`BOUND_METHODS`)
    either works or is refused by name (principles 2 and 22). ``'exact'``
    is a closed-form interval that holds its level without a large-sample
    approximation: Clopper-Pearson's on a probability, Crow's on a
    growth model's demonstrated MTBF. ``offered`` lists what the method
    takes, the default first (its other values too, where it has some:
    ``'pivotal'``, ``'jeffreys'``). The value is read by one rule
    everywhere (:func:`canonical_bound_method`): ``None`` is the
    default, case does not matter, and ``'likelihood'``,
    ``'likelihood-ratio'`` and ``'profile'`` mean ``'lr'``.

    One of the four that is not offered is refused, naming the model
    and the method, why the bound is not there and what to use instead.
    The reason and the alternative are the keyword named after it: a
    clause (why), or a ``(why, use)`` pair where the alternative is not
    the default ``method`` (another method, such as ``band``).
    Left out, the reason is that the bound is not built, and the
    alternative is the default. ``'bca'`` is refused the same way, by
    ``bca=``: left out, the reason is where BCa is offered and the
    alternative the default, with the percentile ``'bootstrap'`` where
    it is offered. ``'parametric_bootstrap'`` (data simulated from the
    fit and refitted) is refused the same way, by
    ``parametric_bootstrap=``. Any other value is refused with the kinds
    a bound comes in and those this method offers.

    ``owner`` is the model (named by :func:`bound_owner`) or the name to
    use for it, and ``name`` the bound method's own. Call it after the
    checks of the model's own state (a model with no data, or no
    covariance), so the alternative it names is one that works.

    Examples
    --------
    >>> from surpyval.utils.validation import check_bound_method
    >>> def check(method):
    ...     return check_bound_method(
    ...         "Model",
    ...         "cb",
    ...         method,
    ...         lr="the estimate has no likelihood to profile",
    ...         bootstrap=("it is a method of its own", "resample(x)"),
    ...     )
    >>> check("wald"), check(None), check("Wald")
    ('wald', 'wald', 'wald')
    >>> check("lr")
    Traceback (most recent call last):
    ...
    ValueError: 'method' must be 'wald'; got 'lr'. Model.cb has no likelihood-ratio bound: the estimate has no likelihood to profile. Use method='wald' (the default).
    >>> check("bootstrap")
    Traceback (most recent call last):
    ...
    ValueError: 'method' must be 'wald'; got 'bootstrap'. Model.cb has no bootstrap bound: it is a method of its own. Use resample(x).
    >>> check("exact")
    Traceback (most recent call last):
    ...
    ValueError: 'method' must be 'wald'; got 'exact'. Model.cb has no exact bound: no closed-form (exact) interval is built for it. Use method='wald' (the default).
    >>> check("no-such")
    Traceback (most recent call last):
    ...
    ValueError: 'method' must be 'wald'; got 'no-such'. A bound is 'wald', 'lr', 'bootstrap' or 'exact' (None is the default, and case does not matter); Model.cb offers 'wald'.
    >>> check("BCa")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: 'method' must be 'wald'; got 'BCa'. Model.cb has no BCa bound: method='bca' is offered by the bootstrap bounds of the parametric distributions ... Use method='wald'.
    """  # noqa: E501
    asked = canonical_bound_method(method, offered)
    if isinstance(asked, str) and asked in offered:
        return asked
    # (a name alone where the bound is not a model's method)
    what = f"{bound_owner(owner)}.{name}" if name else bound_owner(owner)
    if isinstance(asked, str) and asked in BOUND_METHODS:
        given = {
            "wald": wald,
            "lr": lr,
            "bootstrap": bootstrap,
            "exact": exact,
        }[asked]
        why, use = _NOT_BUILT[asked], f"method={offered[0]!r} (the default)"
        if isinstance(given, str):
            why = given
        elif given is not None:
            why, use = given
        note = "{} has no {} bound: {}. Use {}.".format(
            what, _BOUND_METHOD_NAMES[asked], why, use
        )
    elif asked == "parametric_bootstrap":
        why, use = (
            PARAMETRIC_NOT_BUILT,
            f"method={offered[0]!r} (the default)",
        )
        if isinstance(parametric_bootstrap, str):
            why = parametric_bootstrap
        elif parametric_bootstrap is not None:
            why, use = parametric_bootstrap
        note = f"{what} has no parametric bootstrap bound: {why}. Use {use}."
    elif asked == "bca":
        why, use = f"method='bca' is offered by {BCA_OFFERED}", None
        if isinstance(bca, str):
            why = bca
        elif bca is not None:
            why, use = bca
        note = f"{what} has no BCa bound: {why}. " + (
            _bca_use(offered) if use is None else f"Use {use}."
        )
    else:
        note = (
            "A bound is {} (None is the default, and case does not "
            "matter); {} offers {}.".format(
                format_options(BOUND_METHODS),
                what,
                format_options(offered).replace(" or ", " and "),
            )
        )
    raise option_error("method", method, offered, note)


def alpha_ci_error(alpha_ci: Any, note: str | None = None) -> ValueError:
    """The one refusal of an ``alpha_ci`` outside (0, 1), for every
    method that takes it.

    Examples
    --------
    >>> from surpyval.utils.validation import alpha_ci_error
    >>> alpha_ci_error(1.5)
    ValueError("'alpha_ci' must be strictly between 0 and 1; got 1.5")
    """
    message = "'alpha_ci' must be strictly between 0 and 1; got {}".format(
        _plain_value(alpha_ci)
    )
    if not isinstance(alpha_ci, (int, float, np.integer, np.floating)):
        message += " (expected a number, e.g. 0.05)"
    if note:
        message += ". " + note
    return ValueError(message)


def _plain_value(value: Any) -> str:
    """A number as the user wrote it (``1.5``, not ``np.float64(1.5)``);
    anything else as its repr."""
    if isinstance(value, (bool, np.bool_)):
        return repr(bool(value))
    if isinstance(value, (int, np.integer)):
        return repr(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return repr(value)


# The modules of the wrappers between a caller and a method that checks
# its ``alpha_ci`` (``keeps_query_shape``, the renamed-argument shims):
# not callers in their own right.
_WRAPPER_MODULES = ("shapes.py", "deprecation.py")

# The code of the wrappers kept elsewhere (:func:`not_a_caller`).
_WRAPPER_CODES: set = set()


def not_a_caller(wrapper: Any) -> Any:
    """Mark ``wrapper``, the function a decorator puts around a public
    method, as no caller of its own: the method it calls is still called
    by the user (:func:`_called_by_user`), and gives the warnings that are
    for the user alone."""
    _WRAPPER_CODES.add(wrapper.__code__)
    return wrapper


def _called_by_user(depth: int) -> bool:
    """Whether the function ``depth`` frames above the caller of this one
    was called from outside surpyval (or from its tests), looking past
    the wrappers of :data:`_WRAPPER_MODULES` and those marked with
    :func:`not_a_caller`."""
    import os
    import sys

    utils_dir = os.path.dirname(os.path.abspath(__file__))
    package_dir = os.path.dirname(utils_dir) + os.sep
    tests_dir = os.path.join(package_dir, "tests") + os.sep
    wrappers = tuple(os.path.join(utils_dir, m) for m in _WRAPPER_MODULES)
    frame = sys._getframe(depth + 2).f_back
    while frame is not None:
        name = os.path.abspath(frame.f_code.co_filename)
        if name not in wrappers and frame.f_code not in _WRAPPER_CODES:
            break
        frame = frame.f_back
    if frame is None:
        return True
    name = os.path.abspath(frame.f_code.co_filename)
    return not name.startswith(package_dir) or name.startswith(tests_dir)


def check_alpha_ci(alpha_ci: Any, note: str | None = None) -> None:
    """Refuse an ``alpha_ci`` that is not strictly between 0 and 1 (with
    :func:`alpha_ci_error`), and warn of one above 0.5 (#647). Every
    method that takes ``alpha_ci`` calls it first.

    ``alpha_ci`` is the significance level, the bound's total tail
    probability: 0.05 gives a 95% interval. A level above 0.5 is almost
    always the confidence given for it (``alpha_ci=0.95``, as
    ``reliability``'s ``CI=0.95``), which gives a 5% interval, so it is
    warned of, once per call: only where the method checking it was
    called by the user, not where one of surpyval's methods called it in
    turn (``plot`` calls ``cb``, which checks it again).

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.validation import check_alpha_ci
    >>> check_alpha_ci(0.05)
    >>> check_alpha_ci(1.5)
    Traceback (most recent call last):
    ...
    ValueError: 'alpha_ci' must be strictly between 0 and 1; got 1.5
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     check_alpha_ci(0.95)
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    alpha_ci is the significance level: alpha_ci=0.95 gives a 5%
    interval; for a 95% interval pass alpha_ci=0.05.
    """
    try:
        inside = bool(0 < alpha_ci < 1)
    except (TypeError, ValueError):
        # Not a number, or an array (whose comparison has no truth value)
        inside = False
    if not inside:
        raise alpha_ci_error(alpha_ci, note)
    if alpha_ci > 0.5 and _called_by_user(0):
        from surpyval.utils.warnings import caller_stacklevel

        level = float(alpha_ci)
        warnings.warn(
            "alpha_ci is the significance level: alpha_ci={:g} gives a {:g}% "
            "interval; for a {:g}% interval pass alpha_ci={:g}.".format(
                level,
                round(100 * (1 - level), 10),
                round(100 * level, 10),
                round(1 - level, 12),
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


#: The levels the likelihood-ratio bounds are tested up to: 99%, as an
#: ``alpha_ci`` (with room for rounding).
_TESTED_ALPHA = 0.01 * (1.0 - 1e-9)


def ask_for_99_percent() -> str:
    """What :func:`warn_past_tested` says to do where the method called
    offers no other kind of bound (a summary's interval)."""
    return "Ask for alpha_ci=0.01, the furthest level tested"


def warn_past_tested(
    alpha_ci: float,
    method: Any,
    instead: Callable[[], str | None] | None = None,
    depth: int = 0,
) -> None:
    """Warn that a likelihood-ratio bound is asked for past the 99% that
    SurPyval's are tested up to, one-sided or two-sided (#2067). Each
    method that offers one calls it with the ``method`` asked for, and
    any other kind of bound says nothing: a Wald bound is a formula, and
    the bootstrap has its own warning there. An interval that is always
    by the likelihood ratio, with no ``method`` to ask for, gives
    ``"lr"``.

    ``instead`` says how to check the bound, worked out only where the
    warning is given; by default, by another of the method's kinds. It
    warns once per call, as :func:`check_alpha_ci` does; ``depth`` is how
    many functions stand between the method the user calls and the one
    that calls this: 1 in a function that the methods share.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.validation import warn_past_tested
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_past_tested(0.01, "lr")
    ...     warn_past_tested(0.001, "wald")
    ...     warn_past_tested(0.001, "lr")
    >>> len(caught)
    1
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    SurPyval's likelihood-ratio bounds are tested up to 99%, and this one
    is at 99.9% (alpha_ci=0.001): it can be wrong with no other warning.
    Check it with another of the methods this bound method offers (a
    method it does not offer is refused, naming those it does).
    """
    if method is None or canonical_bound_method(method, ("lr",)) != "lr":
        return
    try:
        past = bool(0 < alpha_ci < _TESTED_ALPHA)
    except (TypeError, ValueError):
        return  # (not a level: the method refuses it)
    if not past or not _called_by_user(depth):
        return
    from surpyval._likelihood_ratio.check import instead_text
    from surpyval.utils.warnings import caller_stacklevel

    warnings.warn(
        "SurPyval's likelihood-ratio bounds are tested up to 99%, and this "
        f"one is at {100.0 * (1.0 - alpha_ci):.14g}% "
        f"(alpha_ci={alpha_ci:g}): it can be wrong with no other warning. "
        f"{instead_text(instead() if instead else None)}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def unknown_cause_error(
    cause: Any, causes: Any, name: str = "event"
) -> ValueError:
    """The one refusal of a cause (event type) a competing-risks model or
    its data does not have; ``name`` is the argument it was given as.

    Examples
    --------
    >>> from surpyval.utils.validation import unknown_cause_error
    >>> unknown_cause_error("c", ["a", "b"])
    ValueError("Unknown cause 'c'; the causes are ['a', 'b']. Give 'event' one of them.")
    """  # noqa: E501
    return ValueError(
        f"Unknown cause {cause!r}; the causes are {list(causes)}. Give "
        f"{name!r} one of them."
    )


def no_covariance_error(
    why: str = "the Hessian was singular at the optimum",
) -> ValueError:
    """The one refusal of a standard error or Wald bound from a model that
    carries no parameter covariance.

    Examples
    --------
    >>> from surpyval.utils.validation import no_covariance_error
    >>> print(no_covariance_error())
    The model carries no parameter covariance (the Hessian was singular at the optimum); its standard errors and confidence bounds are unavailable.
    """  # noqa: E501
    return ValueError(
        "The model carries no parameter covariance ({}); its standard "
        "errors and confidence bounds are unavailable.".format(why)
    )


def missing_cause_error(what: str) -> ValueError:
    """The one refusal of a cause-specific call made without its cause.

    Examples
    --------
    >>> from surpyval.utils.validation import missing_cause_error
    >>> missing_cause_error("The CIF")
    ValueError('The CIF is of one cause at a time; pass `event`.')
    """
    return ValueError(f"{what} is of one cause at a time; pass `event`.")


def entry_times(tl: Any, what: str, x: Any = None) -> Any:
    """The entry times ``tl`` of a subdistribution (Fine-Gray) fit,
    checked before anything is decided from them: one number per row of
    ``x`` (a float array), ``None`` for no ``tl``.

    ``tl`` must be numbers, one per row or one for every row, each before
    its row's time. A missing entry time (``None`` or ``NaN``) means the
    row was under observation from the start, as ``-inf`` does, and is
    returned as ``-inf``. Anything else is refused, naming ``tl``, the
    model ``what`` and what a valid ``tl`` is; an entry at or after its
    row's time with how many rows and the first. Every row is checked,
    one a fit would later drop (a missing covariate) too: an entry at or
    after its row's time is a fault in the data wherever it is. ``True``
    and ``False`` are not entry times. Where ``x`` is not one number per
    row the entries are not compared with it: ``x`` itself is refused
    where the rows are checked.

    Examples
    --------
    >>> from surpyval.utils.validation import entry_times
    >>> entry_times([0.0, float("nan")], "FineGray", [2.0, 3.0])
    array([  0., -inf])
    >>> entry_times(1.0, "FineGray", [2.0, 3.0])
    array([1., 1.])
    >>> for bad in ("a", [0.0], [0.0, 3.0]):
    ...     try:
    ...         entry_times(bad, "FineGray", [2.0, 3.0])
    ...     except ValueError as error:
    ...         print(str(error).split(". ")[1].split(",")[0])
    Got 'a'
    Got 1 entry time(s) for 2 row(s)
    Got 1 row(s) with an entry at or after the row's time
    """
    if tl is None:
        return None
    valid = (
        f"{what} takes delayed entry (left truncation) as `tl`: one entry "
        "time (a number) per row, each before its row's time (`tl < x`), "
        "or one number for every row. "
    )
    fix = (
        " It takes no right or interval truncation: pass the entry times "
        "alone, tl=entry."
    )
    try:
        raw = np.asarray(tl)
        # a list such as [True, 1.0] becomes float64 and hides its bool:
        # look at what was given, not at numpy's conversion of it
        given = (
            raw if isinstance(tl, np.ndarray) else np.asarray(tl, dtype=object)
        )
        if raw.dtype == bool or (
            given.dtype == object
            and any(isinstance(v, (bool, np.bool_)) for v in given.ravel())
        ):
            raise TypeError("True and False are not entry times")
        arr = np.asarray(tl, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(valid + f"Got {reprlib.repr(tl)}." + fix) from None
    if arr.ndim > 1:
        raise ValueError(valid + f"Got an array of shape {arr.shape}." + fix)
    try:
        x_arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        x_arr = None
    if x_arr is None or x_arr.ndim != 1:
        # (x itself is refused where the rows are checked)
        return np.where(np.isnan(arr), -np.inf, arr)
    if arr.ndim == 1 and arr.size != x_arr.size:
        raise ValueError(
            valid + f"Got {arr.size} entry time(s) for {x_arr.size} row(s). "
            "Give one for each row of x."
        )
    arr = np.where(np.isnan(arr), -np.inf, np.broadcast_to(arr, x_arr.shape))
    with np.errstate(invalid="ignore"):
        late = np.flatnonzero(arr >= x_arr)
    if late.size:
        first = int(late[0])
        raise ValueError(
            valid + f"Got {late.size} row(s) with an entry at or after the "
            f"row's time, the first row {first} (tl = "
            f"{float(arr[first])!r}, x = {float(x_arr[first])!r}). An "
            "item is under observation only after "
            "its entry: correct those rows' tl or x, or drop them."
        )
    return arr


def late_entry(x: Any, tl: Any) -> bool:
    """Whether some item enters (``tl``) at or after the first time of
    ``x``: delayed entry that changes a subdistribution risk set.

    Entry times that are all before the first time change no risk set,
    and no weight of a subdistribution (Fine-Gray) method, so a method
    takes them as no entry at all: a ``SurpyvalData`` without truncation
    passes its ``tl`` of ``-inf``.

    Examples
    --------
    >>> from surpyval.utils.validation import late_entry
    >>> late_entry([2, 3], None), late_entry([2, 3], [0, 0])
    (False, False)
    >>> late_entry([2, 3], [0, 2.5])
    True
    """
    if tl is None:
        return False
    x_arr = numeric_array(x, "x")
    tl_arr = numeric_array(tl, "tl")
    return bool(x_arr.size and np.any(tl_arr >= np.nanmin(x_arr)))


def refuse_subdistribution_entry(
    x: Any, tl: Any, what: str, instead: str
) -> None:
    """Refuse delayed entry ``tl`` in a subdistribution method that does
    not take it (Gray's test).

    The subdistribution risk set keeps the units that failed from another
    cause; with late entry it needs the truncation weights of Geskus
    (2011), which ``FineGray.fit(..., tl=)`` has and this method does
    not. Entry times that are all before the first time
    (:func:`late_entry`) change no risk set, so they are taken (and
    ignored).

    Examples
    --------
    >>> from surpyval.utils.validation import refuse_subdistribution_entry
    >>> refuse_subdistribution_entry([2, 3], [0, 0], "Gray's test", "")
    >>> try:
    ...     refuse_subdistribution_entry([2, 3], [0, 2.5], "Gray's test", "")
    ... except ValueError as error:
    ...     print(str(error).split(" where")[0])
    Gray's test takes no delayed entry (left truncation, `tl`)
    """
    if not late_entry(x, tl):
        return
    raise ValueError(
        f"{what} takes no delayed entry (left truncation, `tl`) where an "
        "item enters after the first time: its subdistribution risk set "
        "keeps the items that failed from another cause, and with late "
        "entry that needs truncation weights, which it does not have. "
        + instead
    )


def warn_outside_unit_interval(
    p: npt.ArrayLike, what: str = "qf", closed: bool = True
) -> npt.NDArray:
    """Where the probabilities ``p`` given to a quantile function are
    outside [0, 1], with one warning saying so if any are (#576).

    Their quantile is NaN, as scipy's ``ppf`` gives (#485); but a value
    such as 1.5 is not missing, it is a mistake -- most often a
    percentage given for a probability, ``qf(10)`` for the B10 life --
    and it used to give NaN in silence. NaN itself is a missing value
    (principle 3), and is not warned of.

    ``what`` names the method in the message (``"quantile_cb"`` for the
    bounds on the quantiles, #626); ``closed=False`` takes the open
    interval (0, 1) instead, for a parametric ``quantile_cb``, which does
    not bound ``qf(0)`` and ``qf(1)``, the ends of the support.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.validation import warn_outside_unit_interval
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     outside = warn_outside_unit_interval([0.1, 10.0, float("nan")])
    >>> outside
    array([False,  True, False])
    >>> print(caught[0].message)  # doctest: +ELLIPSIS
    qf: 1 of the 3 probabilities given is outside [0, 1] (10.0), ...
    """
    u = np.asarray(p, dtype=float)
    if closed:
        outside = (u < 0) | (u > 1)
        interval = "[0, 1]"
    else:
        outside = (u <= 0) | (u >= 1)
        interval = "(0, 1)"
    noun = "quantile" if what == "qf" else "bound"
    if outside.any():
        from surpyval.utils.warnings import caller_stacklevel

        k = int(outside.sum())
        warnings.warn(
            "{}: {} of the {} probabilities given {} outside {} ({}), "
            "so {} {}{} NaN. `p` is a probability: for the B10 life "
            "pass 0.1, not 10.".format(
                what,
                k,
                u.size,
                "is" if k == 1 else "are",
                interval,
                ", ".join(str(float(v)) for v in u[outside][:3])
                + (", ..." if k > 3 else ""),
                "its" if k == 1 else "their",
                noun,
                " is" if k == 1 else "s are",
            ),
            stacklevel=caller_stacklevel(),
        )
    return outside


def all_in_unit_interval(u: npt.NDArray) -> bool:
    """Whether every value of the float array ``u`` is in [0, 1], none
    NaN: the probabilities a quantile function is nearly always given,
    for which :func:`warn_outside_unit_interval` and the NaN check have
    nothing to do (#769).

    It takes two reductions and makes no array, where those checks make
    four (NaN propagates through ``min`` and ``max``, and fails both
    comparisons). An empty ``u`` gives False, for the full checks.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.validation import all_in_unit_interval
    >>> all_in_unit_interval(np.array([0.0, 0.5, 1.0]))
    True
    >>> all_in_unit_interval(np.array([0.5, float("nan")]))
    False
    >>> all_in_unit_interval(np.array(1.5))
    False
    """
    return unit_interval_range(u) is not None


def unit_interval_range(u: npt.NDArray) -> tuple[float, float] | None:
    """The least and greatest values of the float array ``u`` where
    :func:`all_in_unit_interval` holds, else None: the same two
    reductions, for a caller with a use for them (#798).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.validation import unit_interval_range
    >>> unit_interval_range(np.array([0.25, 0.5, 0.75]))
    (0.25, 0.75)
    >>> unit_interval_range(np.array([0.5, float("nan")])) is None
    True
    """
    if not u.size:
        return None
    lo, hi = float(u.min()), float(u.max())
    if 0.0 <= lo and hi <= 1.0:
        return lo, hi
    return None


def _check_x_not_empty(func: Callable) -> Callable:
    # Decorator to check that x is not empty
    def wrap(obj: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        x = np.array(x)
        if x.size == 0:
            return 0
        # Make sure we are using a numpy array (of 1D)
        x = np.atleast_1d(x)
        result = func(obj, x, *args, **kwargs)
        return result

    return wrap


def check_no_censoring(c: npt.NDArray) -> bool:
    return bool(np.any(np.asarray(c) != 0))


def no_left_or_int(c: npt.NDArray) -> bool:
    c = np.asarray(c)
    return bool(np.any((c == -1) | (c == 2)))


def validate_1d(arr: npt.ArrayLike, name: str) -> npt.NDArray:
    """
    Coerce ``arr`` to a one-dimensional float array, naming it in the
    error when it is not. A scalar becomes a length-one array; anything
    two-dimensional or higher is rejected.
    """
    out = np.atleast_1d(np.asarray(arr, dtype=float))
    if out.ndim != 1:
        raise ValueError(f"'{name}' must be one-dimensional")
    return out


#: What a competing-risks regression offers for left- or interval-censored
#: rows instead.
CR_WINDOWS_INSTEAD = (
    "FineGray and CompetingRisksProportionalHazards take exact and "
    "right-censored rows only. With covariates, fit the cause-specific Cox "
    "model by CoxPH.fit(x, Z, c=c, e=e), or a parametric regression per "
    "cause by ParametricCompetingRisksRegression.fit(x, Z, e, c=c), which "
    "take failures found at "
    "inspections (x as [xl, xr] rows); without covariates, "
    "CompetingRisks.fit(x, e, c=c) (non-parametric) or "
    "ParametricCompetingRisks.fit(x, e, c=c)."
)


def check_left_or_int_cens(
    c: npt.NDArray, instead: str = CR_WINDOWS_INSTEAD
) -> None:
    """Refuse left- (-1) and interval-censored (2) rows, saying why and
    what to use (``instead``, the end of the sentence)."""
    c = np.asarray(c)
    if ((c == -1) | (c == 2)).any():
        raise ValueError(
            "Left- or interval-censored rows (c = -1 or 2) are not "
            f"supported here: {instead}"
        )


def check_Z_and_x(Z: npt.NDArray, x: npt.NDArray) -> None:
    if x.shape[0] != Z.shape[0]:
        raise ValueError("Z must have len(x) number of rows")


def check_e_and_x(e: npt.NDArray, x: npt.NDArray) -> None:
    if e.shape != x.shape:
        raise ValueError(
            "Event vector, e, and duration vector, x, must have same shape"
        )


def check_c_and_e(c: npt.NDArray, e: npt.NDArray) -> npt.NDArray:
    """``e`` checked against ``c`` for a competing-risks fit: a censored
    row's event type is dropped, with a warning (it has not failed); a
    failure without one, a masked cause, is refused, as these fits need
    each failure's type (#928). Returns ``e``, with None for every
    censored row."""
    from surpyval.utils.warnings import named, warn_suspension_types

    e = np.array(e, dtype=object, copy=True)
    c = np.asarray(c)
    typed = np.array([e_i is not None for e_i in e], dtype=bool)
    suspended = (c == 1) & typed
    if suspended.any():
        e[suspended] = None
        warn_suspension_types(
            int(suspended.sum()),
            "rows " + named(np.flatnonzero(suspended).tolist()),
        )
    masked = (c != 1) & ~typed
    if masked.any():
        raise ValueError(
            f"{int(masked.sum())} failure{'' if masked.sum() == 1 else 's'} "
            "(c = 0) with no event type (masked causes): a competing-risks "
            "fit needs each "
            "failure's type: give them one (on a dataset, "
            "relabel_event_types({None: 'unknown'}) makes them a type of "
            "their own), or leave their items out."
        )
    return e


def validate_cr_df_inputs(
    df: Any,
    x_col: str,
    e_col: str,
    c_col: str | None = None,
    n_col: str | None = None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    x = df[x_col].values
    e = df[e_col].values

    if c_col:
        c = df[c_col].values
    else:
        c = None

    if n_col:
        n = df[n_col].values
    else:
        n = None
    return x, c, n, e


def validate_cr_inputs(
    x: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    e: npt.ArrayLike,
    method: str,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    # Validates the inputs prior to be used by the CoxPH model.
    # Use existing surpyval validator. But don't group and sort
    # so as to put it out of order of the event array, e.
    # A missing event (None / NaN) marks a censored observation; if c is not
    # given it is derived from the events.
    e, c = resolve_cr_censoring(e, c, x)
    x, c, n, _ = xcnt_handler(x, c, n, group_and_sort=False)

    e = np.array(e)
    x, c, n = (np.array(a).astype(float) for a in [x, c, n])

    # Check same shape
    check_e_and_x(e, x)

    check_left_or_int_cens(
        c,
        "the Aalen-Johansen estimate needs each failure's time. "
        "CompetingRisks.fit(x, e, c=c) takes such rows, by the "
        "non-parametric maximum-likelihood estimate.",
    )

    # Ensure all cases where c is 0, e is not None and
    # where c is 1 e is None
    e = check_c_and_e(c, e)

    # Two baselines
    # TODO: Add fleming-harrington
    check_option("how", method, FG_BASELINE_OPTIONS)

    return x, c, n, e


def validate_event(mapping: dict, event: Any) -> None:
    if event is not None and event not in mapping:
        raise unknown_cause_error(event, mapping)


def validate_cif_event(event: Any) -> None:
    if event is None:
        raise missing_cause_error("The CIF")


def validate_coxph_df_inputs(
    df: Any,
    x_col: str,
    c_col: str | None,
    n_col: str | None,
    Z_cols: str | list[str] | None,
    formula: str | None,
    tl_col: str | None = None,
    strata_col: str | None = None,
    w_col: str | None = None,
) -> tuple:
    """The arrays of a ``CoxPH.fit_from_df``: ``(x, c, n, tl, strata, Z,
    formula, feature_names, model_spec)``, every column through the one
    mask of the rows with every covariate, and the weights ``w`` last
    where ``w_col`` is given (the tuple is as before without it)."""
    from surpyval.univariate.regression.regression_data import (
        design_matrix_from_df,
    )
    from surpyval.utils.dataframe import check_columns

    # A missing column is named, with the columns there are, as the
    # parametric families' fit_from_df names it (#571, #663); it was a
    # bare KeyError.
    check_columns(
        df,
        x_col=x_col,
        c_col=c_col,
        n_col=n_col,
        tl_col=tl_col,
        strata_col=strata_col,
        w_col=w_col,
    )
    # Rows with a missing covariate drop (with one warning), and the times,
    # flags, counts, entry times and strata with them.
    Z, feature_names, model_spec = design_matrix_from_df(df, Z_cols, formula)
    mask = finite_covariate_mask(Z)
    Z = Z[mask]

    x = df.loc[mask, x_col].values

    if c_col is None:
        c = None
    else:
        c = df.loc[mask, c_col].values

    if n_col is None:
        n = None
    else:
        n = df.loc[mask, n_col].values

    # Delayed-entry times and stratum labels go through the same row mask as
    # the covariates so they stay aligned with ``x`` when rows with missing
    # covariates drop.
    tl = None if tl_col is None else df.loc[mask, tl_col].values
    strata = None if strata_col is None else df.loc[mask, strata_col].values
    # The weights too: a row dropped for a missing covariate drops its
    # weight with it.
    w = None if w_col is None else df.loc[mask, w_col].values

    x, c, n, _ = xcnt_handler(x, c, n, group_and_sort=False)

    out = (x, c, n, tl, strata, Z, formula, feature_names, model_spec)
    return out if w_col is None else out + (w,)
