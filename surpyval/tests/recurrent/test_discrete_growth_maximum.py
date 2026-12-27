"""A growth model of trials says whether its fit is a maximum.

Its search's word was taken: one stopped after five steps gave another
answer (a Gompertz first stage of 0.398 for 0.405) and said nothing (#1602).
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import (
    CrowAMSAADiscrete,
    GompertzGrowth,
    LloydLipow,
    ModifiedGompertzGrowth,
)
from surpyval.tests.conformance.test_stopped_searches import stopped_searches

FAILURES = np.array([14, 11, 9, 7, 5, 4, 3, 3])
TRIALS = np.full(8, 20)
MODELS = [LloydLipow, GompertzGrowth, ModifiedGompertzGrowth]
MODELS += [CrowAMSAADiscrete]
SAID = "did not reach a verified maximum"


def _name(model):
    return type(model).__name__.rstrip("_")


def _fit(model, failures=FAILURES, trials=TRIALS, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model.fit(failures, trials, **how)
    return out, [str(w.message) for w in caught]


def _log_likelihood(r, failures=FAILURES, trials=TRIALS):
    r = np.asarray(r, dtype=float)
    with np.errstate(all="ignore"):
        good = np.where(trials > failures, (trials - failures) * np.log(r), 0)
        bad = np.where(failures > 0, failures * np.log1p(-r), 0)
    value = np.sum(good + bad, axis=-1)
    return np.where(np.isfinite(value), value, -np.inf)


@pytest.mark.parametrize("model", MODELS, ids=_name)
def test_a_fit_says_what_it_reached(model):
    fit, said = _fit(model)
    proven = model is LloydLipow
    assert fit.maximum == ("verified" if proven else "not proven")
    assert (fit.maximum_gap is not None) == proven
    assert not any(SAID in m for m in said)
    again = sp.from_dict(fit.to_dict())
    assert (again.maximum, again.maximum_gap) == (fit.maximum, fit.maximum_gap)
    # a file saved before the model said so
    old = {k: v for k, v in fit.to_dict().items() if "maximum" not in k}
    assert sp.from_dict(old).maximum == "unknown"


@pytest.mark.parametrize("model", MODELS, ids=_name)
def test_a_search_that_stopped_short_does_not_pass(model):
    whole, _ = _fit(model)
    with stopped_searches():
        fit, said = _fit(model)
    short = whole.log_likelihood - fit.log_likelihood
    if model is ModifiedGompertzGrowth:
        # (one of its starts is nearly there: level, to the fits' tolerance)
        assert fit.maximum == "not proven"
        assert 0 < short < 2e-4
        return
    assert fit.maximum == "unverified"
    assert any(SAID in m for m in said)
    assert short > 5e-3


def test_lloyd_lipow_is_proven_the_best():
    # No straight line in 1 / stage has a higher likelihood: a grid of its
    # two ends, all of those with a chance between 0 and 1 at every stage
    fit, _ = _fit(LloydLipow)
    assert 0.0 <= fit.maximum_gap <= 1e-6
    x = 1.0 / np.arange(1.0, 9.0)
    first, last = np.meshgrid(np.linspace(0, 1, 801), np.linspace(0, 1, 801))
    slope = (last - first) / (x[0] - x[-1])
    r = last[..., None] - slope[..., None] * (x - x[-1])
    best = np.max(_log_likelihood(r))
    assert best <= fit.log_likelihood + fit.maximum_gap
    assert best > fit.log_likelihood - 1e-3


def test_no_growth_ends_on_the_edge_and_is_a_maximum_there():
    # More failures as the stages go on: alpha is 0, where the likelihood
    # falls as it comes off, and that is no proof of the kind above
    failures = np.array([3, 4, 5, 6, 8])
    fit, said = _fit(LloydLipow, failures, np.full(5, 20))
    assert fit.params[1] < 1e-6
    assert (fit.maximum, fit.maximum_gap) == ("not proven", None)
    assert not any(SAID in m for m in said)
    level = 1 - np.sum(failures) / 100
    assert fit.params[0] == pytest.approx(level, rel=1e-6)


def test_a_step_that_no_curve_reaches_is_not_a_maximum():
    # One stage at 0.25 and then all at 0.9: the best is a step, which the
    # curves tend to as b and c go to 0 together
    failures = np.array([15, 2, 2, 2, 2])
    fit, said = _fit(ModifiedGompertzGrowth, failures, np.full(5, 20))
    step = _log_likelihood([0.25, 0.9, 0.9, 0.9, 0.9], failures, 20)
    assert step - 1e-2 < fit.log_likelihood < step
    assert fit.maximum == "unverified"
    assert any(SAID in m for m in said)


def test_least_squares_has_no_likelihood_to_be_highest():
    fit, _ = _fit(LloydLipow, method="least_squares")
    assert (fit.maximum, fit.maximum_gap) == ("not applicable", None)
    old = {k: v for k, v in fit.to_dict().items() if "maximum" not in k}
    assert sp.from_dict(old).maximum == "not applicable"
