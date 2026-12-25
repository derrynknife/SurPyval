"""The same default everywhere (principle 15, #379).

Which default is statistically best is a matter of judgement, informed by
the calibration studies; that the choice, once made, is the same however a
model is fitted can be checked. #387 was this bug: ``CoxPH.fit`` defaulted
to Breslow ties while ``fit_from_df`` and ``fit_tvc`` defaulted to Efron,
so the same tied data gave different models by different routes.

- Every entry point of a fitter (``fit``, ``fit_from_df``, ``fit_tvc`` and
  the rest) gives an argument they share the same default.
- The Cox tie-handling default is the same in every model built on Cox
  fits.

Arguments that share a name across *different* fitters mostly mean
different things there (``how``, ``dist``, ``method``), so only named
concepts are compared across fitters.
"""

import importlib
import inspect

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES


def _resolve(dotted):
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


FITTERS = sorted({f for case in CASES for f in case.fitters})


def _entry_points(fitter):
    """name -> signature of each public ``fit*`` method of ``fitter``."""
    from surpyval.utils.deprecation import RenamedAttribute
    from surpyval.utils.removed_names import RemovedName

    owner = fitter if isinstance(fitter, type) else type(fitter)
    out = {}
    for name in dir(fitter):
        if not name.startswith("fit"):
            continue
        if isinstance(
            inspect.getattr_static(owner, name, None),
            (RenamedAttribute, RemovedName),
        ):
            # a deprecated old name, whose defaults are its own until it
            # goes, or a removed one's hint (fit_penalised, removed in
            # v0.31)
            continue
        method = getattr(fitter, name)
        if not callable(method):
            continue
        try:
            out[name] = inspect.signature(method)
        except (TypeError, ValueError):
            continue
    return out


def _same(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        return bool(np.all(a == b))
    except Exception:
        return repr(a) == repr(b)


#: Entry points whose default differs on purpose, ``(fitter, method,
#: argument)``, each with why. A nested case-control fit's exact ties are
#: the design's own likelihood (the conditional likelihood of each matched
#: set, R's ``clogit``), not an approximation chosen for speed as Efron's
#: is for a cohort. ``fit_from_df``'s positional-only ``df`` is the
#: DataFrame, not the Royston-Parmar spline's degrees of freedom, which
#: its keyword ``df`` is (issue #1610).
DIFFERENT_ON_PURPOSE = {
    ("surpyval.RoystonParmar", "fit_from_df", "df"): (
        "the DataFrame, by position; the keyword df is the spline's"
    ),
    ("surpyval.CoxPH", "fit_nested_case_control", "tie_method"): (
        "exact is the conditional likelihood of a matched set (R's clogit)"
    ),
    # ``method`` is the engine of every ``fit_bayes`` ("auto", "grid",
    # "laplace"), not an option fit has: its default is the engine's,
    # not fit's.
    ("surpyval.CoxPH", "fit_bayes", "method"): (
        "the Bayesian engine, as every fit_bayes names it"
    ),
    ("surpyval.CoxPH", "fit_bayes_from_df", "method"): (
        "the Bayesian engine, as every fit_bayes names it"
    ),
    # Efron's ties too, unless breakpoints= is given: that model has no
    # ties to handle, and an explicit tie_method is refused with it, so
    # the default has to tell "not given" apart
    # (test_cox_tie_method_default_is_the_same_everywhere).
    ("surpyval.CoxPH", "fit_bayes", "tie_method"): (
        "None: Efron's, or with breakpoints neither"
    ),
    ("surpyval.CoxPH", "fit_bayes_from_df", "tie_method"): (
        "None: Efron's, or with breakpoints neither"
    ),
}


@pytest.mark.parametrize("dotted", FITTERS)
def test_entry_points_share_defaults(dotted):
    defaults = {}  # argument -> {entry point: default}
    for method, sig in _entry_points(_resolve(dotted)).items():
        for p in sig.parameters.values():
            if (dotted, method, p.name) in DIFFERENT_ON_PURPOSE:
                continue
            if p.default is not inspect.Parameter.empty:
                defaults.setdefault(p.name, {})[method] = p.default
    differing = {
        arg: by
        for arg, by in defaults.items()
        if not all(_same(v, next(iter(by.values()))) for v in by.values())
    }
    assert not differing, f"{dotted}: entry points disagree: {differing}"


def _default(func, arg):
    return inspect.signature(func).parameters[arg].default


def test_cox_tie_method_default_is_the_same_everywhere():
    cr_ph = sp.univariate.competing_risks.CompetingRisksProportionalHazards
    found = {
        "CoxPH.fit": _default(sp.CoxPH.fit, "tie_method"),
        "CoxPH.fit_from_df": _default(sp.CoxPH.fit_from_df, "tie_method"),
        "CoxPH.fit_tvc": _default(sp.CoxPH.fit_tvc, "tie_method"),
        "CompetingRisksProportionalHazards.fit": _default(
            cr_ph.fit, "tie_method"
        ),
    }
    assert set(found.values()) == {"efron"}, found
    # the Bayesian fits' None is Efron's
    x, z = np.array([1.0, 2.0, 2.0, 3.0]), np.array([[0.0], [1.0], [0.0], [1]])
    df = pd.DataFrame({"x": x, "z": z[:, 0]})
    for method, model in (
        ("fit_bayes", sp.CoxPH.fit_bayes(x, z)),
        (
            "fit_bayes_from_df",
            sp.CoxPH.fit_bayes_from_df(df, x_col="x", Z_cols="z"),
        ),
    ):
        assert _default(getattr(sp.CoxPH, method), "tie_method") is None
        assert model.tie_method == "efron"
