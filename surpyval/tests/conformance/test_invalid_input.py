"""Invalid input is refused with a ``ValueError`` naming the argument
(principle 2), for every registered model.

Each case's fixture is corrupted one argument at a time and refitted, and
its fitted model is called with one bad argument at a time. Every such
call must raise a ``ValueError`` (or a subclass) whose message names the
offending argument: not a ``TypeError``, an ``IndexError``, a
``KeyError``, a ``LinAlgError`` or any other exception, and never a
returned model or number.

The inputs are derived from the registry, so a model is covered by being
registered. :func:`inputs` reads

- the case's fixture (``case.data()``) and which of its entries are
  per-row arrays (``case.rows``), covariates (``case.covariates``) and
  whether a row with a missing covariate can be dropped
  (``case.drops_missing_covariate``);
- the signature of the fitter's ``fit``, where the case fits by handing
  the fixture straight to it (:func:`_entry`): the data-model letters it
  takes beyond the fixture's (``c``, ``n``, ``tl``, ``tr``), its options
  whose default is a string, and its declared ``support``;
- ``case.estimators`` (the estimation options), ``case.bounds`` (the
  uncertainty methods and the name of their level) and the functions the
  model is queried by.

The inputs
----------
At the fit (``<letter>`` is each one the case takes):

==================  ====================================================
``short[k]``        the per-row array ``k`` one row shorter than the rest
``empty``           every per-row array empty
``code[c]``         a censoring code that does not exist (7)
``negative[n]``     a count of -1
``zero[n]``         a count of 0
``fractional[n]``   a count of 1.5
``text[k]``         a time (or reading) that is not a number
``nan[k]``          a missing time (or reading)
``inf[x]``          an infinite exactly observed time
``below[x]``        a time below the support the fitter declares
``reversed[x]``     an interval with its left end above its right
``late[tl]``        an entry time at the row's own time (``tl >= x``)
``early[tr]``       a right truncation time below the row's time (not
                    for the recurrent-event models, where it is valid)
``crossed[tl,tr]``  ``tl >= tr``
``nan[Z]``          a missing covariate, where a row is part of a unit
                    and cannot be dropped
``inf[Z]``          an infinite covariate, likewise
``unknown[k]``      a value no option takes, for each option of the fit
                    that takes a string
``keyword``         a keyword argument the fit does not have
==================  ====================================================

Each input changes one argument of a fixture that fits, in one row, so
the refusal it gets is of that change; the argument's name in the
message is the check. Where building an input changes something else
too, the refusal can be for that instead (a flag per row given to a
copula, whose flags are per value; a code put on an interval row): the
inputs are built to avoid it (``_censoring``), and the messages of the
inputs that once were are read in the pull request for #1602 item 8.
Two are refused by a related check that comes first, and still name the
argument changed: ``below[x]`` on the joint models with readings, as a
reading after the (negative) age (the age's own refusal is checked by
their unit tests, without readings); and ``crossed[tl,tr]`` on a row
observed exactly, where ``tl < x <= tr`` already gives ``tl < tr``, so
the entry at or after the row's time is what is refused.

For ``keyword`` alone, Python's own ``TypeError`` ("got an unexpected
keyword argument 'no_such_option'") is a refusal that names the
argument, and is accepted (``DECISIONS.md``, 7 Dec 2026): what the input
is there to catch is a fit that swallows a misspelt option and returns a
model.

Of the fitted model:

====================  ==================================================
``level[m]=v``        the level (``alpha_ci``) of the uncertainty method
                      ``m`` at -0.1, 0, 1 and 1.5
``text query[f]``     a time that is not a number, of each function
``columns query[f]``  covariate rows (or a copula's points) with a
                      column too many
``rows query[f]``     covariate rows that are neither one per time nor
                      one row
``cause query[f]``    a cause (or state) the model does not have
====================  ==================================================

A missing covariate where rows are independent is dropped, not refused
(``test_missing.py``, principle 3). An unknown ``bound=`` and ``on=``
are ``test_options.py``'s (``cb_api``), and the ``method=`` of a bound
method is left to its ``cb_method`` property.

What is not asked
-----------------
An input that does not apply to a case for a reason of the model is
listed in :data:`EXEMPT`, with the reason; a refusal that should happen
and does not is a known failure (:data:`KNOWN`), a strict xfail with
its issue. ``test_tables_are_current`` fails for an entry of either
table that names no case or no input of that case.
"""

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from surpyval.tests.conformance.leaks import quiet
from surpyval.tests.conformance.registry import (
    BIVARIATE,
    CASES,
    WITH_COVARIATES,
    call_native,
    calls,
    cases_for,
    fitted,
    query,
)
from surpyval.utils.data_formats import is_missing_event

# The value given to an option that takes a string, and the keyword no
# fit has.
NO_SUCH_VALUE = "no-such-value"
NO_SUCH_KEYWORD = "no_such_option"
# The levels outside (0, 1) each uncertainty method is given.
LEVELS = (-0.1, 0, 1, 1.5)


@dataclass(frozen=True)
class Invalid:
    """One invalid input of a case: ``run()`` makes the call that must
    refuse, and the refusal must name one of ``names`` (a tuple, or a
    function giving it once the model is fitted)."""

    name: str
    names: Any
    run: Callable[[], Any]
    # Python's own refusal of a call that does not match the signature
    # (a TypeError saying which keyword is unexpected) is accepted too.
    signature: bool = False


# ---------------------------------------------------------------------------
# What a case takes
# ---------------------------------------------------------------------------
def _entry(case):
    """The fitter whose ``fit`` the case hands its whole fixture to
    (``_fit`` in ``registry_families.py``), or ``None`` for a case that
    builds its own call from named entries, which is then given the
    letters and options of its fixture only."""
    return getattr(case.fit, "fitter", None)


def _signature(case):
    fitter = _entry(case)
    if fitter is None:
        return {}
    return dict(inspect.signature(fitter.fit).parameters)


def _support(case):
    """The lower end of the support the case's fitter declares, or
    ``None`` (no declared support, or one unbounded below)."""
    fitter = _entry(case)
    if fitter is None:
        return None
    support = getattr(fitter, "support", None)
    if support is None:
        support = getattr(getattr(fitter, "dist", None), "support", None)
    if support is None or not np.isfinite(support[0]):
        return None
    return float(support[0])


def _rows(case, data):
    return [k for k in case.rows if k in data]


def _exact_row(data):
    """A row whose time is exactly observed: the first with ``c == 0``;
    without ``c``, the first with a cause (a row with none is censored),
    or the first row."""
    c = data.get("c")
    if c is None and np.ndim(data.get("e")) == 1:
        c = [int(is_missing_event(v)) for v in data["e"]]
    if c is None or np.ndim(c) != 1:
        return 0
    exact = np.flatnonzero(np.asarray(c) == 0)
    return int(exact[0]) if exact.size else None


def _is_interval(case, data):
    """Whether the fixture's ``x`` is [left, right] pairs."""
    return case.interface != BIVARIATE and np.ndim(data.get("x")) == 2


def _refit(case, data):
    def run():
        with quiet():
            return case.fit(data)

    return run


def _changed(data, key, change, dtype=float):
    out = dict(data)
    value = np.array(data[key], dtype=dtype)
    change(value)
    out[key] = value
    return out


def _set(k, v):
    def change(value):
        if value.ndim == 1:
            value[k] = v
        else:
            value[k, 0] = v

    return change


# ---------------------------------------------------------------------------
# Invalid fits
# ---------------------------------------------------------------------------
#: Fixture columns that reach the fit inside another argument (the
#: covariates a copula regression's fixture holds one by one).
_INSIDE = {"load": "Z", "group": "Z"}


def _lengths(case, data):
    out = []
    rows = _rows(case, data)
    if len(rows) < 2:
        return out
    for key in rows:
        bad = dict(data)
        bad[key] = data[key][:-1]
        # A shorter ``x`` leaves every other array too long: any of them
        # may be the one named.
        names = tuple(rows) if key == "x" else (_INSIDE.get(key, key),)
        out.append(Invalid(f"short[{key}]", names, _refit(case, bad)))
    return out


def _empty(case, data):
    rows = _rows(case, data)
    if not rows:
        return []
    bad = dict(data)
    for key in rows:
        bad[key] = data[key][:0]
    return [Invalid("empty", tuple(rows), _refit(case, bad))]


def _with_letter(case, data, key, fill):
    """The fixture with the letter ``key`` (``fill`` on every row where
    the fixture leaves it out), or ``None`` where the case does not take
    it."""
    if key in data:
        return dict(data, **{key: np.array(data[key], dtype=float)})
    if key not in _signature(case) or "x" not in data:
        return None
    return dict(data, **{key: np.full(len(data["x"]), fill, dtype=float)})


def _censoring(case, data):
    bad = _with_letter(case, data, "c", 0)
    if bad is None:
        return []
    x = np.asarray(data["x"]) if "x" in data else None
    if x is not None and x.ndim == 2 and not _is_interval(case, data):
        # One flag per value (a copula's columns are its dimensions): a
        # flag per row would be refused for its shape, before its code.
        bad["c"] = np.zeros(x.shape) if "c" not in data else bad["c"]
    k = 0
    if _is_interval(case, data):
        # A row whose ends are equal: on one whose ends differ the code
        # would be refused for the interval window, before its value.
        equal = np.flatnonzero(x[:, 0] == x[:, 1])
        if not equal.size:
            return []
        k = int(equal[0])
    bad["c"] = bad["c"].astype(int)
    if bad["c"].ndim == 1:
        bad["c"][k] = 7
    else:
        bad["c"][k, 0] = 7
    return [Invalid("code[c]", ("c",), _refit(case, bad))]


def _counts(case, data):
    out = []
    for name, value in (("negative", -1), ("zero", 0), ("fractional", 1.5)):
        bad = _with_letter(case, data, "n", 1)
        if bad is None or bad["n"].ndim != 1:
            continue
        bad["n"][0] = value
        if name != "fractional":
            bad["n"] = bad["n"].astype(int)
        out.append(Invalid(f"{name}[n]", ("n",), _refit(case, bad)))
    return out


def _times(case, data):
    out = []
    for key in ("x", "y"):
        if key not in data or key not in case.rows:
            continue
        text = _changed(data, key, _set(0, "a"), dtype=object)
        out.append(Invalid(f"text[{key}]", (key,), _refit(case, text)))
        nan = _changed(data, key, _set(1, np.nan))
        out.append(Invalid(f"nan[{key}]", (key,), _refit(case, nan)))
    if "x" not in data or "x" not in case.rows:
        return out
    k = _exact_row(data)
    if k is not None:

        def infinite(value):
            if _is_interval(case, data):
                value[k] = np.inf
            else:
                _set(k, np.inf)(value)

        bad = _changed(data, "x", infinite)
        out.append(Invalid("inf[x]", ("x",), _refit(case, bad)))
    low = _support(case)
    if low is not None:

        def below(value):
            if _is_interval(case, data):
                value[k or 0] = low - 1.0
            else:
                _set(k or 0, low - 1.0)(value)

        bad = _changed(data, "x", below)
        out.append(Invalid("below[x]", ("x",), _refit(case, bad)))
    if _is_interval(case, data):
        x = np.asarray(data["x"], dtype=float)
        wide = np.flatnonzero(x[:, 0] < x[:, 1])
        if wide.size:
            j = int(wide[0])

            def swap(value):
                value[j] = value[j][::-1]

            bad = _changed(data, "x", swap)
            out.append(Invalid("reversed[x]", ("x",), _refit(case, bad)))
    return out


def _truncation(case, data):
    out = []
    if "x" not in data or case.interface == BIVARIATE:
        return out
    k = _exact_row(data)
    k = 0 if k is None else k
    x = np.asarray(data["x"], dtype=float)
    lo, hi = float(np.min(x[k])), float(np.max(x[k]))
    late = _with_letter(case, data, "tl", -np.inf)
    if late is not None:
        late["tl"][k] = hi
        out.append(Invalid("late[tl]", ("tl",), _refit(case, late)))
    early = _with_letter(case, data, "tr", np.inf)
    if early is not None and not case.interface.startswith("counting"):
        # Not given to the recurrent-event models: there a right
        # truncation time below an event is valid, the end of the window
        # in which that unit's events were recorded (selection by tr,
        # #924), so the input would test nothing.
        early["tr"][k] = lo - 1.0
        out.append(Invalid("early[tr]", ("tr",), _refit(case, early)))
    if late is not None and early is not None:
        crossed = dict(late, tr=np.array(early["tr"]))
        crossed["tl"][k] = crossed["tr"][k] = hi + 1.0
        out.append(
            Invalid("crossed[tl,tr]", ("tl", "tr"), _refit(case, crossed))
        )
    return out


def _covariates(case, data):
    key = case.covariates
    if key is None or key not in data or case.drops_missing_covariate:
        return []
    out = []
    for name, value in (("nan", np.nan), ("inf", np.inf)):
        bad = _changed(data, key, _set(3, value))
        out.append(Invalid(f"{name}[{key}]", (key,), _refit(case, bad)))
    return out


def _options(case, data):
    """Each option of the fit that takes a string: the case's estimation
    options, the string entries of its fixture, and the parameters of
    the fitter's ``fit`` whose default is a string."""
    keys = [k for k, v in case.estimators.items() if isinstance(v[0], str)]
    keys += [k for k, v in data.items() if isinstance(v, str)]
    keys += [
        k for k, p in _signature(case).items() if isinstance(p.default, str)
    ]
    out = []
    for key in dict.fromkeys(keys):
        bad = dict(data, **{key: NO_SUCH_VALUE})
        out.append(Invalid(f"unknown[{key}]", (key,), _refit(case, bad)))
    if _entry(case) is not None:
        bad = dict(data, **{NO_SUCH_KEYWORD: 1})
        out.append(
            Invalid(
                "keyword",
                (NO_SUCH_KEYWORD,),
                _refit(case, bad),
                signature=True,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Invalid calls of the fitted model
# ---------------------------------------------------------------------------
def _parameter(case, fname, position):
    """A function giving the name of ``model.<fname>``'s argument at
    ``position``."""

    def names():
        method = getattr(fitted(case), fname)
        return (list(inspect.signature(method).parameters)[position],)

    return names


def _levels(case):
    # test_options.py's own call of each uncertainty method, with the
    # level replaced.
    from surpyval.tests.conformance import test_options as options

    out = []
    for spec in case.bounds:
        functions = (
            options._functions(case, spec)
            if spec.kind == "function"
            else [(None, None)]
        )
        fname, event = functions[0]
        for level in LEVELS:

            def run(spec=spec, level=level, fname=fname, event=event):
                return options._raw(
                    case, spec, fitted(case), "two-sided", level, fname, event
                )

            out.append(
                Invalid(f"level[{spec.name}]={level}", (spec.level,), run)
            )
    return out


def _queries(case):
    out = []
    for fname, event in calls(case):
        label = fname if event is None else f"{fname},{event}"
        x = np.asarray(query(case, fname), dtype=float)
        # The covariates of a valid call: the case's rows, or its first
        # row for a model that takes one vector a call.
        Z = None
        if case.interface in WITH_COVARIATES:
            Z = np.asarray(case.Z, dtype=float)
            Z = Z if case.z_style == "paired" else Z[0]

        def text(fname=fname, event=event, x=x, Z=Z):
            bad = np.full(x.shape, "a", dtype=object)
            return call_native(case, fitted(case), fname, bad, Z, event)

        out.append(
            Invalid(f"text query[{label}]", _parameter(case, fname, 0), text)
        )
        if case.interface == BIVARIATE:

            def wide(fname=fname, x=x):
                bad = np.column_stack([x, x[:, 0]])
                return call_native(case, fitted(case), fname, bad)

            out.append(
                Invalid(
                    f"columns query[{label}]", _parameter(case, fname, 0), wide
                )
            )
        if case.interface in WITH_COVARIATES and fname != "qf":

            def columns(fname=fname, event=event, x=x, Z=Z):
                bad = (
                    np.column_stack([Z, Z[:, 0]])
                    if Z.ndim == 2
                    else np.r_[Z, Z[0]]
                )
                return call_native(case, fitted(case), fname, x, bad, event)

            out.append(
                Invalid(
                    f"columns query[{label}]",
                    _parameter(case, fname, 1),
                    columns,
                )
            )
            if Z.ndim == 2 and len(Z) > 2:

                def rows(fname=fname, event=event, x=x, Z=Z):
                    return call_native(
                        case, fitted(case), fname, x, Z[:-1], event
                    )

                first = _parameter(case, fname, 0)
                second = _parameter(case, fname, 1)
                out.append(
                    Invalid(
                        f"rows query[{label}]",
                        lambda first=first, second=second: first() + second(),
                        rows,
                    )
                )
    for fname in case.event_functions:
        position = 2 if case.interface in WITH_COVARIATES else 1

        def cause(fname=fname):
            x = query(case, fname)
            Z = None
            if case.interface in WITH_COVARIATES:
                Z = np.asarray(case.Z, dtype=float)
                Z = Z if case.z_style == "paired" else Z[0]
            return call_native(case, fitted(case), fname, x, Z, NO_SUCH_VALUE)

        out.append(
            Invalid(
                f"cause query[{fname}]",
                _parameter(case, fname, position),
                cause,
            )
        )
    return out


def inputs(case):
    """Every invalid input of ``case``, in a fixed order."""
    data = case.data()
    out = []
    for make in (
        _lengths,
        _empty,
        _censoring,
        _counts,
        _times,
        _truncation,
        _covariates,
        _options,
    ):
        out += make(case, data)
    out += _levels(case)
    out += _queries(case)
    names = [i.name for i in out]
    assert len(set(names)) == len(names), (case.name, names)
    return out


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------
def names_argument(message, names):
    """Whether ``message`` names one of the arguments ``names``: the name
    as a word of its own (``'tl'``, ``tl=``, ``tl[3]``; not the ``e`` of
    "e.g." nor the ``c`` of ``c_col``)."""
    return any(
        re.search(rf"(?<![\w.]){re.escape(name)}(?![\w]|\.\w)", message)
        for name in names
    )


def outcome(invalid):
    """What the invalid call did: ``("refused", message)`` for a
    ``ValueError``, ``("unnamed", message)`` for one that names none of
    the arguments, ``(<exception type>, message)`` for another
    exception, and ``("returned", <type>)`` where it returned."""
    try:
        result = invalid.run()
    except ValueError as error:
        names = invalid.names() if callable(invalid.names) else invalid.names
        message = str(error)
        if names_argument(message, names):
            return "refused", message
        return "unnamed", f"names none of {names}: {message}"
    except TypeError as error:
        message = str(error)
        if invalid.signature and re.search(
            rf"unexpected keyword argument '{NO_SUCH_KEYWORD}'", message
        ):
            return "refused", message
        return "TypeError", message
    except Exception as error:  # noqa: BLE001 (the property is the type)
        return type(error).__name__, str(error)
    return "returned", type(result).__name__


# ---------------------------------------------------------------------------
# Inputs that do not apply, and refusals that are missing
# ---------------------------------------------------------------------------
# (case pattern, input pattern) -> why the input is a valid one for the
# case, or cannot be given to it. In a pattern ``*`` stands for any text;
# nothing else is special.
_OUTCOME_COUNT = (
    "n = 0 is allowed where a fitter documents it, as the count of an "
    "outcome seen no times (Conventions, n; the maintainer's decision of "
    "10 Dec 2026): fit([1, 0], n=[0, 20]) is no ones in 20 (counts that "
    "are all 0 are refused)"
)
EXEMPT: dict[tuple[str, str], str] = {
    ("*[offset]", "below[x]"): (
        "with offset=True the support starts at the fitted offset gamma, "
        "which lies below every observation: no finite time is below it "
        "(an infinite one is refused, inf[x])"
    ),
    ("CauseSpecificPanelCount*", "zero[n]"): (
        "n = 0 is allowed, as for PanelCount*: none of that cause was "
        "found at the inspection"
    ),
    ("PanelCount*", "zero[n]"): (
        "n = 0 is allowed where a fitter documents it (Conventions, n): "
        "n is the number of events seen between two visits, and none is "
        'a count ("0 where none were found")'
    ),
    ("Bernoulli", "zero[n]"): _OUTCOME_COUNT,
    ("FixedEventProbability", "zero[n]"): _OUTCOME_COUNT,
    ("DiscreteTimeCompetingRisks*", "zero[n]"): (
        "n = 0 is allowed where a fitter documents it: as "
        "DiscreteTimeRegression, a row seen no times"
    ),
    ("DiscreteTimeRegression*", "zero[n]"): (
        "n = 0 is allowed where a fitter documents it, as the count of an "
        "outcome seen no times (Conventions, n; the maintainer's decision "
        "of 10 Dec 2026): a row seen no times, which carries no life"
    ),
    ("IndependenceCopula", "level[param_cb*"): (
        "the independence copula has no parameter, so there is no "
        "param_cb call to make (test_options.py makes none either)"
    ),
}

# (case pattern, input pattern) -> the issue and what happens instead of
# the refusal: a strict xfail.
KNOWN: dict[tuple[str, str], str] = {}


def _matches(pattern, name):
    """Whether ``name`` is ``pattern``, in which ``*`` is any text."""
    return re.fullmatch(re.escape(pattern).replace(r"\*", ".*"), name)


def _lookup(table, case, name):
    for (case_pattern, input_pattern), reason in table.items():
        if _matches(case_pattern, case.name) and _matches(input_pattern, name):
            return reason
    return None


def _params():
    params = []
    for param in cases_for("invalid_input"):
        case = param.values[0]
        for invalid in inputs(case):
            if _lookup(EXEMPT, case, invalid.name) is not None:
                continue
            marks = list(param.marks)
            reason = _lookup(KNOWN, case, invalid.name)
            if reason is not None:
                marks.append(pytest.mark.xfail(strict=True, reason=reason))
            params.append(
                pytest.param(
                    invalid, id=f"{case.name}-{invalid.name}", marks=marks
                )
            )
    return params


@pytest.mark.parametrize("invalid", _params())
def test_invalid_input_is_refused_naming_the_argument(invalid):
    kind, detail = outcome(invalid)
    assert kind == "refused", f"{kind}: {detail}"


def test_tables_are_current():
    # An exemption or a known failure that matches no input of any case
    # is stale: the case was renamed or removed, or the input no longer
    # exists.
    names = {(case.name, i.name) for case in CASES for i in inputs(case)}
    for label, table in (("EXEMPT", EXEMPT), ("KNOWN", KNOWN)):
        for case_pattern, input_pattern in table:
            assert any(
                _matches(case_pattern, c) and _matches(input_pattern, i)
                for c, i in names
            ), f"{label}[{case_pattern!r}, {input_pattern!r}] matches nothing"
    both = [key for key in EXEMPT if key in KNOWN]
    assert not both, both


def test_every_case_is_given_invalid_input():
    # No case is left out but by its ``exclude``, which states a reason.
    covered = {p.values[0].name for p in cases_for("invalid_input")}
    for case in CASES:
        assert case.name in covered or "invalid_input" in case.exclude
