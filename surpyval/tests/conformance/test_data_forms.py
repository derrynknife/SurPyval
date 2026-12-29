"""Every form of data is used or refused, never dropped (principle 1), for
every registered model.

Each case's fixture is given, one at a time, each letter of the data model
and each censoring code, whether or not the model takes it. The fit must
then either

- **use** it: return a model whose predictions or parameters differ from
  those of the fit without it (:data:`SAME` lists where the same answer is
  the right one, with the reason), and, for the forms with two spellings,
  the same model by both (:data:`SPELLINGS`); or
- **refuse** it: raise a ``ValueError`` that names the letter and says what
  to do instead -- a public model that takes that form of data, which the
  test checks that it does, an option of the same fit, or how to write the
  data (:data:`REWRITTEN`).

A letter the fit has no argument for is refused the same way, not with
Python's ``TypeError`` (which names no model), so a new model is covered by
being registered.

The forms
---------
==============  ========================================================
``c=1``, ...    three exact rows (or a unit's) made right censored,
                left censored, or an interval around their time (a pair
                in ``x``), each its own form
``xl,xr``       the interval form with its ends as ``xl`` and ``xr``,
                taken wherever the pair in ``x`` is
``n``           three rows counted once, twice and three times more
``tl``          every second row entering between the first time and its
                own
``tr``          every second exact row seen only up to 1.5 times its time
``t``           both, as pairs
``w``           a weight of 3 on three rows
``e``           an event type on every event, of two kinds
``i``           two rows a unit
``s``           two states
``a``           a terminal flag of 0
``Z``           one covariate
``hr``          a hazard ratio of 2, where the fit has the argument
``offset``      a threshold, where the fit has the argument
==============  ========================================================

The recurrent, multi-state and multivariate fixtures get the same forms
written as their rows need them (:func:`_history_forms`,
:func:`_state_forms`, :func:`_pair_forms`). A form a fixture already holds
is not asked again.

``test_the_ways_in_agree`` then gives the forms a ``fit`` used to its
``fit(data)`` and ``fit_from_df``, which must give the same model, and the
letters it refused, which they must refuse too.
"""

import functools
import importlib
import inspect
import re

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.tests._shared_fits import once
from surpyval.tests.conformance.leaks import quiet
from surpyval.tests.conformance.registry import (
    BIVARIATE,
    CASES,
    fitted,
    predictions,
    reference,
)
from surpyval.tests.conformance.registry_cases import _readings
from surpyval.utils.data_formats import is_missing_event
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.ways_out import WHO_TAKES, public_name, who_takes

#: Cases with fits of seconds: in the full run only.
SLOW = re.compile(
    r"\[bayes\]|, bayes\]|Joint|Beta4|GeneralizedF|GeneralizedGamma"
    r"|Hypoexponential|BetaGeometric|RandomSurvivalForest|D=3|lfp-counts"
)

#: Cases with no ``fit`` to give the data to.
NOT_FITTED = {
    "NeverOccurs": "a fixed model, not fitted",
    "InstantlyOccurs": "a fixed model, not fitted",
    "InducedFailureDistribution": "derived from a fitted degradation model",
}

_UNIFORM = (
    "the likelihood is largest with the ends at the smallest and largest "
    "value, whatever the counts, weights and windows"
)
_CONSTANT = (
    "with a constant intensity the likelihood depends on how many events "
    "there were in the time watched, not on when"
)
#: Where the fit with the form is rightly the fit without it.
SAME: dict[tuple[str, str], str] = {
    **{("Uniform", form): _UNIFORM for form in ("n", "w", "tl", "tr", "t")},
    **{
        ("Uniform", form): "some units between the first and the last "
        "failure, no longer seen to fail, leave the best ends at the two"
        for form in ("c=1", "c=-1", "c=2", "xl,xr")
    },
    **{
        ("Uniform[censored]", form): "a failure in a range between the best "
        "ends is as likely, but for a constant, as one at a known age"
        for form in ("c=2", "xl,xr")
    },
    ("ExactEventTime", "n"): "one event time, bracketed whatever the counts",
    ("ExactEventTime", "c=-1"): "the rows are left censored already",
    ("SurvivalTree[exponential]", "e"): (
        "the causes split the units in the same places, so their survival "
        "is the same; what they add is each cause's cif"
    ),
    **{
        (name, "c=-1"): _CONSTANT
        for name in (
            "HPP",
            "HPP[bayes]",
            "ProportionalIntensityHPP[bayes]",
        )
    },
}

_WITHOUT_FRAILTY = r"leave out 'frailty'"
_IN_Z = r"put the stratum in Z"
_NO_C = r"so leave c out"
#: Ways of writing the data, or of asking for the fit, that a refusal may
#: name in place of a model.
REWRITTEN = {
    "c=0": _NO_C,
    "c=1": _NO_C,
    "c=-1": rf"{_WITHOUT_FRAILTY}|{_IN_Z}|{_NO_C}",
    "c=2": (
        rf"{_WITHOUT_FRAILTY}|{_IN_Z}|{_NO_C}|secondary clock"
        r"|by its ends, xl and xr|as the two checks it is"
    ),
    "xl,xr": (
        rf"{_WITHOUT_FRAILTY}|{_IN_Z}|secondary clock|as the two checks it is"
    ),
    "n": r"repeat the row|its own row|on every row|one row per",
    "t": rf"{_WITHOUT_FRAILTY}|columns? of t\b|as the check it is",
    "tl": (
        r"two columns of t\b|SecondaryClock\(\.\.\., tl=\.\.\.\)"
        r"|as the check it is|and leave tl out"
    ),
    "tr": (
        rf"{_WITHOUT_FRAILTY}|{_IN_Z}|two columns of t\b"
        r"|'i' \(the unit of each row\) is needed|as the check it is"
    ),
    "w": (
        rf"{_IN_Z}|counts n for identical|with the weights, \w+\.fit\("
        r"|with weights of your own, use CoxPH\.fit\("
        r"|no recurrent model takes weights"
    ),
    "e": r"fit each cause with CoxPH",
    "i": (
        r"[Gg]ive each unit one row|rows overlap the previous row"
        r"|recurrent models in surpyval\.recurrent take them"
        r"|fit each unit on its own"
    ),
    "a": r"leave a out|SurpyvalData\(x, c, i=i, a=a\)",
    "hr": r"model\.sf\(t\) \*\* hr",
    "offset": r"subtract a known",
}

_JOINT = (
    "WeibullJointAFT",
    "WeibullJointAFT[causes]",
    *(
        f"WeibullJointPH{form}"
        for form in ("", "[slope]", "[cumulative]", "[value+slope]", "[lag]")
    ),
    *(
        f"WeibullJointPH[{form}]"
        for form in (
            "weight",
            "diagonal",
            "spline",
            "causes",
            "markers",
            "markers+causes",
        )
    ),
)
_NARROW = "the grid says it is too coarse for so little data"
#: Forms whose refusal is of the input the form makes of this fixture, a
#: rule of the data and not something the model does not take.
OWN_RULE: dict[tuple[str, str], str] = {
    **{
        (name, form): "each unit is read at age 0, before it would enter"
        for name in _JOINT
        for form in ("tl", "t")
    },
    **{
        (name, "i"): "ids match a Measurements, and the readings are by row"
        for name in _JOINT
    },
    ("CrowAMSAA[bayes]", "t"): _NARROW,
    ("CauseSpecificNHPP[bayes]", "tl"): _NARROW,
    ("ARI[bayes]", "tl"): _NARROW,
    **{
        (name, form): "these few rows are proven to have no maximum"
        for name in ("ExpoWeibull", "GeneralizedGamma")
        for form in ("c=1", "c=-1")
    },
    ("LandmarkCox", "i"): "a unit's rows out of order, of a SurpyvalData",
    ("LandmarkCox", "a"): "a unit whose only event did not end its life",
    ("ExactEventTime", "c=1"): "a check of 'not yet' after an 'already'",
    ("ParametricCompetingRisksRegression", "c=1"): (
        "with three failures fewer, no unit without the covariate fails of "
        "cause b, so its coefficient has no finite estimate"
    ),
    **{
        (name, "c=1"): "the same: every failure of cause b left has it"
        for name in (
            "CompetingRisksProportionalHazards[Fine-Gray]",
            "CompetingRisksFrailty",
            "CompetingRisksFrailty[entry]",
            "DiscreteTimeCompetingRisks",
            "DiscreteTimeCompetingRisks[logit,constant]",
        )
    },
}

#: Forms that no model takes with what the case holds; the refusal says so,
#: or which half to leave out.
NO_MODEL: dict[tuple[str, str], str] = {
    ("CompetingRisks[interval]", "w"): (
        "weights with competing risks found at inspections"
    ),
    ("DestructiveDegradation", "c=2"): "a reading known only to a range",
}

#: Forms a fit takes and fails another rule with.
KNOWN: dict[tuple[str, str], str] = {}

#: Pairs of forms that are one form spelt twice (a fit of states has no
#: ``c``: its pair is ``x,x``).
SPELLINGS = {"xl,xr": "c=2", "t": "tl,tr"}

#: How a message names each form's letter.
NAMED = {
    "c": r"\bc(_col)?\b|censor|interval|\bx[lr]_cols?\b",
    "xl": r"\bx[lr]?\b|interval|censor",
    "n": r"\bn\b|count",
    "tl": r"\btl?\b|left truncat",
    "tr": r"\btr?\b|right truncat",
    "t": r"\bt[lr]?\b|truncat",
    "w": r"\bw\b|weight",
    "e": r"\be\b|event type|cause",
    "i": r"\bi\b|unit",
    "s": r"\bs\b|state",
    "a": r"\ba\b|terminal",
    "Z": r"\bZ\b|covariate",
    "hr": r"\bhr\b",
    "offset": r"\boffset\b",
}


# ---------------------------------------------------------------------------
# The forms
# ---------------------------------------------------------------------------
def _codes(data):
    """Each row's censoring code: ``c``, or what a cause left blank says."""
    if "c" in data:
        return np.array(data["c"], dtype=int)
    rows = len(data["x"])
    if "e" in data:
        return np.array([int(is_missing_event(v)) for v in data["e"]])
    return np.zeros(rows, dtype=int)


def _spread(x, among, k=3):
    """``k`` of the rows ``among``, spread over their times."""
    among = among[np.argsort(x[among], kind="stable")]
    k = min(k, max(1, among.size // 3))
    at = np.linspace(0, among.size - 1, k + 2)[1:-1]
    return among[at.round().astype(int)]


def _blank(data, rows):
    e = np.array(data["e"], dtype=object)
    e[rows] = None
    return e


def _ends(x):
    x = np.asarray(x, dtype=float)
    return np.column_stack([x, x]) if x.ndim == 1 else x.copy()


def _row_forms(case, data):
    """The forms of a fixture with one row per unit (or per count of
    units)."""
    ends = _ends(data["x"])
    low, high = ends.T
    rows = len(low)
    c = _codes(data)
    exact = np.flatnonzero(c == 0)
    some = _spread(low, exact if exact.size else np.flatnonzero(c != 1))
    second = np.zeros(rows, dtype=bool)
    second[np.argsort(low, kind="stable")[1::2]] = True
    whole = not case.continuous

    def flagged(code):
        out = dict(data, c=np.where(np.isin(np.arange(rows), some), code, c))
        if code == 1 and "e" in data:
            out["e"] = _blank(data, some)
        if np.ndim(data["x"]) == 2 and code != 2:
            out["x"] = ends.copy()
            out["x"][some, 0] = high[some]
        if code == 2 and "y" not in data:
            # (a degradation row's flag is of its reading, y)
            pair = ends.copy()
            v = pair[some, 0]
            top = 0.99 if high.max() < 1 else np.inf
            top = np.minimum(top, data["tr"][some]) if "tr" in data else top
            pair[some] = np.column_stack(
                [v - 1, v + 1]
                if whole
                else [0.7 * v, np.minimum(1.3 * v, top)]
            )
            out["x"] = pair
        return out

    def ranges():
        out = flagged(2)
        out["xl"], out["xr"] = _ends(out.pop("x")).T
        return out

    entry = np.full(rows, -np.inf)
    if "tl" in data:
        entry = np.array(data["tl"], dtype=float)
    between = (low.min() + low) / 2
    between = np.floor(between) if whole else between
    tl = np.where(second & (between < low), np.maximum(between, entry), entry)
    if case.name.startswith("DiscreteTimeRegression"):
        tl = np.maximum(tl, 0)  # (whole counts already survived)
    late = high + 2 if whole else 1.5 * high
    late = late if high.max() >= 1 else np.minimum(late, 0.95)
    tr = np.where(second & (c != 1), late, np.inf)
    counts = np.array(data.get("n", np.ones(rows, dtype=int)))
    counts[some] += np.arange(1, some.size + 1)
    # (in twos: a covariate that alternates would tell the kinds apart, and
    # a regression has no finite estimate then)
    kinds = np.array(["one", "one", "two", "two"] * rows, dtype=object)[:rows]
    kinds[c == 1] = None
    z = np.sin(np.arange(rows))
    if "i" in data:
        z = z[np.unique(data["i"], return_inverse=True)[1]]
    out = {
        "c=1": lambda: flagged(1),
        "c=-1": lambda: flagged(-1),
        "c=2": lambda: flagged(2),
        "xl,xr": ranges,
        "n": lambda: dict(data, n=counts),
        "tl": lambda: dict(data, tl=tl),
        "tr": lambda: dict(data, tr=tr),
        "t": lambda: dict(_without(data, "tl"), t=np.column_stack([tl, tr])),
        "tl,tr": lambda: dict(data, tl=tl, tr=tr),
        "w": lambda: dict(
            data, w=np.where(np.isin(np.arange(rows), some), 3.0, 1.0)
        ),
        "e": lambda: dict(data, e=kinds),
        "i": lambda: dict(data, i=np.arange(rows) // 2),
        "s": lambda: dict(data, s=np.array(["u", "v"] * rows)[:rows]),
        "a": lambda: dict(data, a=np.zeros(rows, dtype=int)),
        "Z": lambda: dict(data, Z=z[:, None]),
        "hr": lambda: dict(data, hr=2.0),
        "offset": lambda: dict(data, offset=True),
    }
    if "c" not in data:
        out["c=0"] = lambda: dict(data, c=c)
    return out


def _without(data, *keys):
    return {k: v for k, v in data.items() if k not in keys}


def _history_forms(case, data):
    """The forms of a fixture whose rows are the events of units, each
    unit's in order."""
    x = np.asarray(data["x"], dtype=float)
    rows = len(x)
    i = np.asarray(data["i"]) if "i" in data else np.zeros(rows, dtype=int)
    c = _codes(data)
    history = [np.flatnonzero(i == u) for u in dict.fromkeys(i.tolist())]
    first = np.array([h[0] for h in history])

    def each(values):
        """One value per unit, on each of its rows."""
        out = np.empty(rows)
        for h, v in zip(history, values):
            out[h] = v
        return out

    def left():
        flags = c.copy()
        flags[first] = -1
        return dict(data, c=flags)

    def counted():
        flags, pair = c.copy(), _ends(x)
        for h in history:
            if h.size > 1 and c[h[1]] == 0:
                flags[h[1]] = 2
                pair[h[1], 0] = (x[h[0]] + x[h[1]]) / 2
        return dict(data, c=flags, x=pair)

    def ranges():
        out = counted()
        out["xl"], out["xr"] = out.pop("x").T
        return out

    def counts():
        # (a count above 1 is for a row counted in an interval)
        out = counted() if "c" in data else dict(data)
        n = np.array(data.get("n", np.ones(rows, dtype=int)))
        at = np.flatnonzero(_codes(out) == 2) if "c" in data else first
        n[at] += 1
        return dict(out, n=n)

    # Each unit enters a little before its first event, so after the
    # events that others have had by then
    tl = each(0.8 * x[first])
    tr = each([1.2 * x[h[-1]] for h in history])
    kinds = np.array(["one", "two"] * rows, dtype=object)[:rows]
    kinds[c == 1] = None
    out = {
        "c=-1": left,
        "c=2": counted,
        "xl,xr": ranges,
        "n": counts,
        "tl": lambda: dict(data, tl=tl),
        "tr": lambda: dict(data, tr=tr),
        "t": lambda: dict(data, t=np.column_stack([tl, tr])),
        "tl,tr": lambda: dict(data, tl=tl, tr=tr),
        "w": lambda: dict(data, w=np.where(i == i[0], 3.0, 1.0)),
        "e": lambda: dict(data, e=kinds),
        "i": lambda: dict(data, i=np.arange(rows) // 2),
        "s": lambda: dict(data, s=np.array(["u", "v"] * rows)[:rows]),
        "a": lambda: dict(data, a=np.zeros(rows, dtype=int)),
        "Z": lambda: dict(
            data, Z=each(np.sin(np.arange(len(first))))[:, None]
        ),
    }
    if "c" not in data:
        out["c=0"] = lambda: dict(data, c=c)
    return out


def _state_forms(case, data):
    """The forms of a fixture whose rows are stays in states, or the
    visits of a panel."""
    x = np.asarray(data["x"], dtype=float)
    if x.ndim == 2:
        x = x[:, 1]
    rows = len(x)
    c = np.zeros(rows, dtype=int)
    if "e" in data:
        c = np.array([int(is_missing_event(v)) for v in data["e"]])
    start = np.asarray(data.get("tl", np.zeros(rows)), dtype=float)
    moved = np.flatnonzero(c == 0)[[1, 4]]
    entered = np.array(["dead"] * rows, dtype=object)

    def flagged(code):
        flags = c.copy()
        flags[moved] = code
        out = dict(data, c=flags)
        if code == 1 and "e" in data:
            out["e"] = _blank(data, moved)
        if code == 2:
            out["x"] = looked()
        return out

    def looked():
        pair = _ends(x)
        pair[moved, 0] = (start[moved] + x[moved]) / 2
        return pair

    ranged = _without(data, "x")
    counts = np.array(data.get("n", np.ones(rows, dtype=int)))
    counts[moved] += 1
    if "i" in data and "n" in data:
        # (a unit's rows stand for the same number of units)
        same = np.isin(data["i"], np.asarray(data["i"])[moved])
        counts = np.where(same, np.asarray(data["n"]) + 1, data["n"])
    tr = np.where((np.arange(rows) % 2 == 0) & (c == 0), 1.5 * x, np.inf)
    return {
        "c=0": lambda: dict(data, c=c),
        "c=1": lambda: flagged(1),
        "c=-1": lambda: flagged(-1),
        "c=2": lambda: flagged(2),
        "x,x": lambda: dict(data, x=looked()),
        "xl,xr": lambda: dict(ranged, xl=looked()[:, 0], xr=x),
        "n": lambda: dict(data, n=counts),
        "tl": lambda: dict(data, tl=0.5 * x),
        "tr": lambda: dict(data, tr=tr),
        "t": lambda: dict(
            _without(data, "tl", "tr"), t=np.column_stack([start, tr])
        ),
        "w": lambda: dict(data, w=np.where(c == 0, 3.0, 1.0)),
        "e": lambda: dict(data, e=entered),
        "a": lambda: dict(data, a=np.zeros(rows, dtype=int)),
        "Z": lambda: dict(data, Z=np.sin(np.arange(rows))[:, None]),
    }


def _pair_forms(case, data):
    """The forms of a fixture with several lifetimes a row."""
    x = np.asarray(data["x"], dtype=float)
    rows, series = x.shape
    some = np.array([rows // 4, rows // 2, 3 * rows // 4])
    c = np.array(data.get("c", np.zeros((rows, series))), dtype=int)
    # (the ends of the intervals the fixture has, and its times elsewhere)
    first = np.where(c == 2, data.get("xl", x), x)
    last = np.where(c == 2, data.get("xr", x), x)

    def flagged(code):
        flags = c.copy()
        flags[some, 0] = code
        return dict(data, c=flags)

    def ranges(as_pairs):
        low, high = first.copy(), last.copy()
        low[some, 0] *= 0.7
        high[some, 0] *= 1.3
        if as_pairs:
            return dict(flagged(2), x=np.stack([low, high], axis=-1))
        return dict(flagged(2), xl=low, xr=high)

    tl = np.full((rows, series), -np.inf)
    tl[::2, 0] = 0.5 * x[::2, 0]
    tr = np.full((rows, series), np.inf)
    tr[::2, 0] = 1.5 * last[::2, 0]
    counts = np.array(data.get("n", np.ones(rows, dtype=int)))
    counts[some] += 1
    out = {
        "c=1": lambda: flagged(1),
        "c=-1": lambda: flagged(-1),
        "c=2": lambda: ranges(as_pairs=True),
        "xl,xr": lambda: ranges(as_pairs=False),
        "n": lambda: dict(data, n=counts),
        "tl": lambda: dict(data, tl=tl),
        "tr": lambda: dict(data, tr=tr),
        "t": lambda: dict(data, t=np.stack([tl, tr], axis=-1)),
        "w": lambda: dict(data, w=np.linspace(1.0, 3.0, rows)),
        "e": lambda: dict(data, e=np.array(["one", "two"] * rows)[:rows]),
        "i": lambda: dict(data, i=np.arange(rows) // 2),
        "s": lambda: dict(data, s=np.array(["u", "v"] * rows)[:rows]),
        "a": lambda: dict(data, a=np.zeros(rows, dtype=int)),
        "Z": lambda: dict(data, Z=np.sin(np.arange(rows))[:, None]),
    }
    if "c" not in data:
        out["c=0"] = lambda: dict(data, c=c)
    return out


@functools.cache
def _forms(name):
    """Form -> a function giving the case's fixture in that form."""
    case = _case(name)
    data = case.data()
    if case.interface == BIVARIATE:
        out = _pair_forms(case, data)
    elif case.interface.startswith("states"):
        out = _state_forms(case, data)
    elif case.interface.startswith("counting"):
        out = _history_forms(case, data)
    else:
        out = _row_forms(case, data)
    held = {"e", "i", "s", "Z", "w", "a"} & set(data)
    if "state" in data:
        held.add("s")
    if "Z" in case.call_kwargs:
        held.add("Z")  # (covariates under names of its own)
    if "tl" in data and case.interface.startswith("states"):
        held.add("tl")
    if "tr" in data:
        held |= {"tr", "t", "tl,tr"}
    # (options, which a fit without them need not explain)
    held |= {"hr", "offset"} - _arguments(case)
    return {form: make for form, make in out.items() if form not in held}


def _arguments(case):
    """The arguments of the case's fitters' ``fit`` (``fit_bayes``)."""
    method = "fit_bayes" if "bayes" in case.name else "fit"
    out = set()
    for path in case.fitters:
        module, _, name = path.rpartition(".")
        fitter = getattr(importlib.import_module(module), name)
        if hasattr(fitter, method):
            fit = inspect.signature(getattr(fitter, method))
            out |= set(fit.parameters)
    return out


def _case(name):
    return next(case for case in CASES if case.name == name)


# ---------------------------------------------------------------------------
# The fit of each form
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True, scope="module")
def _each_joint_fit_once():
    """A joint model's search made once for each set of records it is given
    (``_shared_fits.once``): it takes minutes, and the two spellings of a
    window (:data:`SPELLINGS`) are to come to the same records. A spelling
    that comes to others, as one that is dropped or misread does, is fitted
    to them."""
    from surpyval.univariate.joint import joint_ph

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_ph, "_fit", once(joint_ph._fit))
        yield


def _numbers(case, model, predicted=None):
    """Every prediction, and the parameters where they are numbers. A
    model with covariates its case does not have (a degradation path given
    a stress) has no predictions at the case's query. ``predicted()`` gives
    them where they are known already."""
    try:
        out = predicted() if predicted else predictions(case, model)
    except ValueError as error:
        if not re.search("pass Z|vector Z|give Z", str(error)):
            raise
        out = {}
    params = getattr(model, "params", None)
    try:
        out["params"] = np.atleast_1d(np.asarray(params, dtype=float))
    except (TypeError, ValueError):
        pass
    return out


def _own_numbers(case):
    """:func:`_numbers` of the case's own fit, what it predicts made once."""
    return _numbers(case, fitted(case), lambda: reference(case))


def _distance(a, b):
    """The largest relative difference between two fits' numbers."""
    if a.keys() != b.keys():
        return np.inf
    out = 0.0
    for key in a:
        x, y = a[key], b[key]
        if x.shape != y.shape or np.any(np.isfinite(x) != np.isfinite(y)):
            return np.inf
        ok = np.isfinite(x)
        if ok.any():
            size = 1e-12 + np.abs(x[ok]) + np.abs(y[ok])
            out = max(out, float(np.max(np.abs(x[ok] - y[ok]) / size)))
    return out


def _seeded(fit, data):
    """``fit(data)`` under a fixed global seed (a forest's draws), leaving
    the global state as it was."""
    state = np.random.get_state()
    np.random.seed(0)
    try:
        with quiet():
            return fit(data)
    finally:
        np.random.set_state(state)


def _try(fit, data):
    """What the fit made of the data: a model, or the error it raised."""
    try:
        return _seeded(fit, data)
    except NoFiniteMaximumError as error:
        if "no peak at any offset" not in str(error):
            return error
        # (which it says of the likelihood of the data: they were read)
        with fit_anyway():
            return _seeded(fit, data)
    except Exception as error:
        return error


@functools.cache
def _outcome(name, form):
    case = _case(name)
    got = _try(case.fit, _forms(name)[form]())
    return got if isinstance(got, Exception) else _numbers(case, got)


# ---------------------------------------------------------------------------
# Who takes what
# ---------------------------------------------------------------------------
@functools.cache
def _public():
    """Name -> the public fitters of that name, with a ``fit``."""
    out = {}
    for case in CASES:
        for path in case.fitters:
            module, _, name = path.rpartition(".")
            fitter = getattr(importlib.import_module(module), name)
            if hasattr(fitter, "fit"):
                out[name] = fitter
    return out


def _named(text, but=""):
    """The public fitters a message names, other than ``but``."""
    return [
        name
        for name in _public()
        if name != but and re.search(rf"\b{name}\b", text)
    ]


def _letter(form):
    if form.startswith("c="):
        return "c"
    return form.split(",")[0]


@functools.cache
def _takes(name, form):
    """Whether the public fitter ``name`` takes ``form``: for a censoring
    code, or an interval, whether a registered case of it is fitted with
    it; for a letter, whether its ``fit`` (or ``fit_tvc``) has the
    argument."""
    fitter = _public()[name]
    form = "c=1" if form == "c=0" else form
    if form in ("c=-1", "c=1", "c=2", "xl,xr"):
        if form != "c=1" and name.startswith("CauseSpecificPanelCount"):
            return True  # (counts by type between looks, as n, not by c)
        cases = [
            case
            for case in CASES
            if any(path.rpartition(".")[2] == name for path in case.fitters)
            and "bayes" not in case.name
        ]
        for case in cases:
            if np.ndim(case.data().get("x")) == 2 and form != "c=1":
                return True  # (a fixture of intervals)
            if case.interface.startswith("counting") and form == "c=1":
                return "c" in case.data()
            asked = "c=2" if form == "xl,xr" else form
            if not isinstance(_outcome(case.name, asked), Exception):
                return True
            if form == "xl,xr" and not isinstance(
                _outcome(case.name, form), Exception
            ):
                return True
        return False
    letters = {"tl": ("tl", "t"), "tr": ("tr", "t"), "t": ("t", "tl", "tr")}
    letters = letters.get(form, ("s", "state") if form == "s" else (form,))
    taken = set(inspect.signature(fitter.fit).parameters)
    if form == "i" and hasattr(fitter, "fit_tvc"):
        taken |= set(inspect.signature(fitter.fit_tvc).parameters)
    if form == "a":
        return name == "JointFrailty"  # (held by a SurpyvalData)
    return bool(taken & set(letters))


def _with(fit, data):
    return fit(**data)


def _option_that_takes(case, form, text):
    """Whether the message names an option of the same fit
    (``how='MLE'``), or of the fitter it is a method of, with which the
    form is taken."""
    fitter = getattr(case.fit, "fitter", None)
    options = re.findall(r"\b(how|heuristic|family)='([\w-]+)'", text)
    for key, value in options:
        fit, data = case.fit, _forms(case.name)[form]()
        if key == "family" and hasattr(fitter, "family"):
            if value == fitter.family:
                continue
            other = sp.Frailty(fitter.dist, family=value)
            fit = functools.partial(_with, other.fit)
        else:
            data = dict(data, **{key: value})
        if not isinstance(_try(fit, data), Exception):
            return True
    return False


#: Cases whose own options do not go with a finite ``tr``, as that refusal
#: says: the fit without them takes the window.
WINDOW_WITH_ANOTHER = ("CoxPH[strata]",)


def _check_the_other_spelling(case, form, text):
    """A refusal that says to give the window another way (the columns of
    ``t``, or ``tl`` and ``tr``) is not followed by the refusal of that."""
    if case.name in WINDOW_WITH_ANOTHER:
        return
    data = _forms(case.name)[form]()
    sides = {"tl": -np.inf, "tr": np.inf}
    if form == "t" and "columns of t as tl and tr" in text:
        window = np.asarray(data["t"], dtype=float)
        other = dict(_without(data, "t"), tl=window[:, 0], tr=window[:, 1])
    elif form in sides and "two columns of t" in text:
        window = [
            np.broadcast_to(data.get(side, none), len(data["x"]))
            for side, none in sides.items()
        ]
        other = dict(_without(data, *sides), t=np.column_stack(window))
    else:
        return
    got = _try(case.fit, other)
    # (it may ask for the units, which the window is of)
    asks = "is needed" in str(got)
    assert (
        not isinstance(got, ValueError) or asks
    ), f"{case.name} with {form} is sent from {text!r} to {str(got)!r}"


def _check_refusal(case, form, error):
    """The error names the letter and what to do instead."""
    text = str(error)
    said = f"{case.name} with {form}: {type(error).__name__}: {text}"
    assert isinstance(error, ValueError), said
    assert re.search(NAMED[_letter(form)], text), f"names no letter. {said}"
    if re.search(REWRITTEN.get(form, r"(?!)"), text):
        _check_the_other_spelling(case, form, text)
        return
    if case.interface.startswith("states") and form.startswith("c="):
        assert re.search(r"\be\b.*blank", text), said
        return
    own = case.name.split("[")[0]
    if "bayes" in case.name:
        # A Bayesian fit may point to the same model's ``fit``, and says so
        assert "maximum" in text or not re.search(
            rf"\b{own}\b(?!\.fit)", text
        ), f"names itself. {said}"
        own = ""
    if any(_takes(name, form) for name in _named(text, but=own)):
        return
    assert _option_that_takes(
        case, form, text
    ), f"names no model that takes it. {said}"


# ---------------------------------------------------------------------------
# The properties
# ---------------------------------------------------------------------------
def _params():
    out = []
    for case in CASES:
        if case.name in NOT_FITTED:
            continue
        marks = [pytest.mark.slow] if SLOW.search(case.name) else []
        for form in _forms(case.name):
            if form in ("tl,tr", "x,x"):
                continue  # (the other spelling of another)
            known = KNOWN.get((case.name, form))
            also = [pytest.mark.xfail(reason=known)] if known else []
            out.append(
                pytest.param(
                    case, form, id=f"{case.name}-{form}", marks=marks + also
                )
            )
    return out


@pytest.mark.parametrize("case, form", _params())
def test_every_form_is_used_or_refused(case, form):
    got = _outcome(case.name, form)
    other = SPELLINGS.get(form)
    if form == "xl,xr" and case.interface.startswith("states"):
        other = "x,x"
    if form == "xl,xr" and case.interface != BIVARIATE:
        # Another spelling of the pairs: taken where they are
        pairs = _outcome(case.name, other)
        assert isinstance(got, Exception) == isinstance(pairs, Exception), got
    if isinstance(got, Exception):
        if (case.name, form) in OWN_RULE:
            assert isinstance(got, (ValueError, TypeError)), got
            return
        if (case.name, form) in NO_MODEL:
            assert isinstance(got, ValueError), got
            assert re.search(NAMED[_letter(form)], str(got)), got
            return
        _check_refusal(case, form, got)
        return
    base = _own_numbers(case)
    if form == "c=0" or (case.name, form) in SAME:
        # Every row's flag as it is without c, or a form that rightly
        # changes nothing
        assert _distance(got, base) < 1e-4
        return
    assert _distance(got, base) > 1e-7, (
        f"{case.name} gives the same model with {form} as without it: the "
        "fit dropped it, or the case's entry in the registry did (its fit "
        "must pass every argument on, as fit(**d) does)"
    )
    if case.interface == BIVARIATE:
        return  # (whose windows are t alone, and intervals xl and xr)
    if other in _forms(case.name):
        same = _outcome(case.name, other)
        assert not isinstance(same, Exception), same
        assert _distance(got, same) < 1e-4, f"{form} is not {other}"


#: Sentences that say how to write the data for the fit itself.
SAYS_HOW = {("sampled", "n"), ("nested-sets", "c"), ("nested-sets", "tl")}


def test_the_tables_are_current():
    for table in (SAME, OWN_RULE, NO_MODEL, KNOWN):
        for name, form in table:
            assert form in _forms(name), (name, form)


@pytest.mark.parametrize(
    "kind, form",
    [(kind, form) for kind in WHO_TAKES for form in WHO_TAKES[kind]],
)
def test_who_takes_is_true(kind, form):
    # Every model the table names for a form of data takes it.
    text = who_takes(form, kind)
    if (kind, form) in (("states", "c"), ("states-regression", "c")):
        form = "range"  # (the sentence is of a move found between looks)
    if (kind, form) == ("panel", "c"):
        form = "e"  # (censored where e is blank)
    names = _named(text)
    if (kind, form) in SAYS_HOW or form == "a" and "leave a out" in text:
        assert not names
        return
    assert names, text
    asked = {"inspected": ("c=-1", "c=2"), "range": ("xl,xr",), "c": ("c=1",)}
    for one in asked.get(form, (form,)):
        for name in names:
            assert _takes(name, one), f"{name} does not take {one}: {text}"


def test_a_refusal_names_the_fit_as_it_is_written():
    # (WeibullAFT.fit said that "AFTFitter.fit" does not take e)
    for name, fitter in _public().items():
        assert public_name(fitter, "its class.fit") == name


# ---------------------------------------------------------------------------
# fit(data) and fit_from_df
# ---------------------------------------------------------------------------
_LETTERS = ("x", "c", "n", "t", "xl", "xr", "tl", "tr", "Z", "e", "i", "s")


def _by_data(case, data):
    held = {k: data[k] for k in (*_LETTERS, "a", "w") if k in data}
    rest = _without(data, *held)
    if "tl" in held and case.interface.startswith("counting"):
        # A unit's later rows start where the one before them ended
        rows = np.arange(len(held["x"]))
        i = np.asarray(held.get("i", np.zeros(rows.size)))
        later = np.r_[False, i[1:] == i[:-1]]
        ends = np.asarray(held["x"], dtype=float)
        held["tl"] = np.where(later, np.r_[0.0, ends[:-1]], held["tl"])
    if "state" in rest:
        held["s"] = rest.pop("state")
    elif "e" in held and "c" not in held:
        held["c"] = _codes(data)
    return case.fit({"x": sp.SurpyvalData(**held), **rest})


def _by_readings(case, data):
    """The fit of a fleet's readings held by a SurpyvalData, each unit's
    life still running."""
    m = _readings(data)
    ones = np.ones(m.n_units)
    life = sp.SurpyvalData(1e4 * ones, c=ones, i=m.ids, m=m)
    return case.fit({"x": life, **_without(data, "x", "y", "i")})


def _by_frame(case, data):
    """The fit from a DataFrame, a column per letter."""
    entry = case.fit.fitter.fit_from_df
    data = dict(data, **_fixed(case))
    rows = len(data["x"])
    parameters = inspect.signature(entry).parameters
    columns, names = {}, {}
    if np.ndim(data["x"]) == 2:
        data["xl"], data["xr"] = np.asarray(data.pop("x")).T
        if parameters["x_col"].default is inspect.Parameter.empty:
            names["x_col"] = None
    for key, value in list(data.items()):
        if key not in (*_LETTERS, "a", "w", "state", *case.rows):
            continue
        if key == "cluster" and "cluster_col" not in parameters:
            continue  # (an option: a label for each row of x)
        value = data.pop(key)
        if key == "Z":
            value = np.asarray(value)
            names["Z_cols"] = [f"Z{k}" for k in range(value.shape[1])]
            columns |= dict(zip(names["Z_cols"], value.T))
            continue
        one = np.empty(rows, dtype=object)
        one[:] = list(value)
        columns[key] = one if np.ndim(value) != 1 else value
        names["group_col" if key == "groups" else f"{key}_col"] = key
    return entry(pd.DataFrame(columns), **names, **data)


def _fixed(case):
    """The options the case's fit adds to its fixture."""
    fit = case.fit
    cells = zip(fit.__code__.co_freevars, fit.__closure__ or ())
    return dict(next(c.cell_contents for n, c in cells if n == "fixed"))


def _route_cases():
    return [
        pytest.param(case, id=case.name)
        for case in CASES
        if getattr(case.fit, "fitter", None) is not None
        and case.interface != BIVARIATE
        and not SLOW.search(case.name)
    ]


@pytest.mark.parametrize("case", _route_cases())
def test_the_ways_in_agree(case):
    """What ``fit`` takes as arrays, ``fit(data)`` and ``fit_from_df`` take
    and use the same; what it refuses, they refuse, naming the way out.
    (The slow cases are of the classes of the others.)"""
    forms = _forms(case.name)
    routes = {"data": _by_data, "frame": _by_frame}
    for way in list(routes):
        # (a fit whose rows are not a SurpyvalData's takes none)
        base = _try(functools.partial(routes[way], case), case.data())
        if isinstance(base, Exception):
            assert re.search(
                "SurpyvalData|Data with states|count of 0", str(base)
            ), base
            del routes[way]
    for form in forms:
        if form in ("xl,xr", "x,x", "tl,tr", "a", "c=0", "c=1"):
            continue
        if form == "t":
            continue  # (a SurpyvalData and a frame hold tl and tr)
        if form.startswith("c=") and case.interface.startswith("states"):
            continue  # (a fit with no c, which a SurpyvalData gives a row)
        if (case.name, form) in KNOWN:
            continue
        arrays = _outcome(case.name, form)
        for way, fit in routes.items():
            got = _try(functools.partial(fit, case), forms[form]())
            said = f"{case.name} with {form} by {way}"
            if isinstance(arrays, Exception):
                assert isinstance(got, Exception), f"{said}: not refused"
                if (case.name, form) not in {**OWN_RULE, **NO_MODEL}:
                    _check_refusal(case, form, got)
                continue
            assert not isinstance(got, Exception), f"{said}: {got!r}"
            assert _distance(_numbers(case, got), arrays) < 1e-4, said


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in CASES
        if "bayes]" in case.name and case.interface != BIVARIATE
    ],
)
def test_a_bayesian_fit_takes_the_data_as_fit_does(case):
    # A regression's fit_bayes(data) asked for the covariates the data held
    fit = functools.partial(_by_data, case)
    if {"y", "i"} <= set(case.data()):
        fit = functools.partial(_by_readings, case)
    got = _try(fit, case.data())
    if isinstance(got, Exception):
        # (a panel's states are those seen at its visits, which no
        # SurpyvalData holds: test_a_fit_of_arrays_says_so)
        assert case.name.startswith(("CauseSpecific", "ParametricPanel")), got
        assert re.search("SurpyvalData|Data with states", str(got)), got
        return
    base = _own_numbers(case)
    assert _distance(_numbers(case, got), base) < 1e-4
