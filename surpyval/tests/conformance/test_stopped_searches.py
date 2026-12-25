"""A search that stopped early does not pass for one that arrived.

scipy says that a search succeeded where its own tolerances are met, which
can be short of the maximum, and a fit that takes its word reports estimates
that are wrong in silence. So every fit that maximises a likelihood checks the
point it reports itself (principle 13). Here every scipy search of a fit is
stopped after one step and *says that it succeeded*, and the fit is asked what
it reached:

- it is at a maximum by the independent check of ``test_maximum.py``, where it
  says so (closed forms are, and fits that take Newton steps of their own), and
  one that is "verified" is no lower than the fit left alone;
- it has "no finite maximum" only where the fit left alone has none either: a
  search that stopped on its way up has not seen that there is no top;
- otherwise it is "unverified", with the warning, or refused.

The starved fits of ``test_maximum.py`` start far away or have no maximum, and
few of them stop short: most find the maximum again.
"""

import contextlib
import re
import sys

import numpy as np
import pytest
import scipy.optimize

import surpyval as sp
from surpyval.tests.conformance.registry import CASES, reg_data
from surpyval.tests.conformance.test_maximum import (
    UNVERIFIED,
    _check,
    _neg_ll,
    _said,
)
from surpyval.utils.no_maximum import AT_A_MAXIMUM

#: scipy's searches, and each one's option for the most steps it takes.
SEARCHES = {
    name: getattr(scipy.optimize, name)
    for name in ("minimize", "root", "least_squares")
}
#: The package's own limits on the steps of its loops, by their names.
_LIMITS = re.compile(r"MAX_?ITER|MAX_STEPS|ITERATIONS|NEWTON_STEPS")
STEPS = 1


def _stopped(name, search):
    def stop(fun, x0, *args, **kwargs):
        if name == "least_squares":
            kwargs["max_nfev"] = STEPS
        else:
            options = dict(kwargs.get("options") or {})
            options.pop("maxfev", None)
            options.pop("maxfun", None)
            options["maxiter"] = STEPS
            if name == "root" and kwargs.get("method", "hybr") == "hybr":
                del options["maxiter"]
                options["maxfev"] = STEPS + 2 * np.size(x0)
            kwargs["options"] = options
        out = search(fun, x0, *args, **kwargs)
        out["success"], out["status"] = True, 0
        return out

    return stop


@contextlib.contextmanager
def stopped_searches():
    """Every scipy search that the package makes takes one step, and says
    that it succeeded."""
    short = {name: _stopped(name, f) for name, f in SEARCHES.items()}
    undo = []
    for at, module in list(sys.modules.items()):
        ours = at.startswith("surpyval") and ".tests" not in at
        if module is None or not (ours or at == "scipy.optimize"):
            continue
        for attribute, value in list(vars(module).items()):
            new = next((short[n] for n in short if value is SEARCHES[n]), None)
            if ours and type(value) is int and _LIMITS.search(attribute):
                new = STEPS
            if new is not None:
                undo.append((module, attribute, value))
                setattr(module, attribute, new)
    try:
        yield
    finally:
        for module, attribute, value in undo:
            setattr(module, attribute, value)


#: Fits whose likelihood has no highest point: the fit left alone reports a
#: local maximum, and one stopped on the way to the infinite one says so.
UNBOUNDED = ("LogisticAH",)


def _cases():
    """Every likelihood fit; in the quick run, one for each class of model."""
    seen = set()
    for case in CASES:
        if not case.applies("maximum"):
            continue
        slow = case.model_class in seen or case.is_slow("maximum")
        if not slow:
            seen.add(case.model_class)
        marks = [pytest.mark.slow] if slow else []
        yield pytest.param(case, id=case.name, marks=marks)


@pytest.mark.parametrize("case", _cases())
def test_a_stopped_search_is_not_a_maximum(case):
    data = case.data()
    full, _ = _said(lambda: case.fit(data))
    with stopped_searches():
        try:
            model, said = _said(lambda: case.fit(data))
        except ValueError:
            return  # refused, saying why (the convergence property)
    short = np.inf
    if _neg_ll(model) is not None:
        short = _neg_ll(model) - _neg_ll(full)
    _check(case, model, said, data, short)
    if model.maximum == "no finite maximum" and case.name not in UNBOUNDED:
        assert full.maximum == "no finite maximum", said
    if model.maximum == "verified" and np.isfinite(short):
        assert short <= 1e-6


#: Fits by options of a fitter that the registry has no case for.
OPTIONS = {
    "WeibullPH[w]": (sp.WeibullPH, {"w": True}),
    "WeibullPH[fixed]": (sp.WeibullPH, {"fixed": {"beta": 2.0}}),
    "WeibullAFT[fixed coefficient]": (sp.WeibullAFT, {"fixed": {"coef_0": 0}}),
    "WeibullPH[ridge]": (sp.WeibullPH, {"penalizer": 0.1}),
    "WeibullPH[lasso]": (sp.WeibullPH, {"penalizer": 0.02, "l1_ratio": 1.0}),
    "CoxPH[w]": (sp.CoxPH, {"w": True}),
    "CoxPH[firth]": (sp.CoxPH, {"firth": True}),
    "CoxPH[ridge]": (sp.CoxPH, {"penalizer": 0.1}),
    "CoxPH[exact]": (sp.CoxPH, {"tie_method": "exact"}),
    "CoxPH[breslow]": (sp.CoxPH, {"tie_method": "breslow"}),
}


@pytest.mark.parametrize("name", OPTIONS)
def test_a_stopped_search_with_an_option_is_not_a_maximum(name):
    fitter, options = OPTIONS[name]
    data = reg_data()
    # (rounded, for ties to break)
    x = np.maximum(np.round(np.asarray(data["x"], dtype=float)), 1.0)
    options = dict(options)
    if "w" in options:
        options["w"] = np.random.default_rng(20261225).uniform(0.5, 2, x.size)

    def fit():
        return fitter.fit(x, data["Z"], c=data["c"], **options)

    full, _ = _said(fit)
    assert full.maximum in AT_A_MAXIMUM
    with stopped_searches():
        model, said = _said(fit)
    warned = any(UNVERIFIED in message for message in said)
    assert warned == (model.maximum == "unverified"), said
    if not warned:
        # as the fit left alone, which is at a maximum
        assert model.maximum == full.maximum
        np.testing.assert_allclose(model.params, full.params, rtol=1e-3)
