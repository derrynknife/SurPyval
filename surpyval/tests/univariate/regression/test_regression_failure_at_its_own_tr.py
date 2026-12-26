"""Regressions of data in which a unit failed at the very end of its own
window (``x`` equal to its ``tr``). Where that proves that the baseline's own
likelihood has no upper limit (``parametric/test_failure_at_its_own_tr.py``),
neither has a regression's: with every coefficient at 0 each unit has the
baseline's law. The searches ended "unverified", with no finite likelihood or
in an error, after up to 13 seconds."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton
from surpyval.univariate.regression import _no_maximum as no_maximum
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf
Z = np.array([0.0, 1, 0, 1, 1])[:, None]
LATER = {"x": [1.0, 3, 5, 8, 9], "tr": [1.0, INF, INF, INF, INF]}
#: (the limits of an exponentiated Weibull gather the later failures)
CLOSE = {"x": [1.0, 3, 3.1, 3.2, 3.4], "tr": [1.0, INF, INF, INF, INF]}
DATA = {
    "GeneralizedGamma": LATER,
    "GeneralizedF": LATER,
    "Uniform": LATER,
    "ExpoWeibull": CLOSE,
}
KINDS = ("PH", "PO", "AFT")


def _fitter(kind, name):
    return getattr(sp, kind)(getattr(sp, name))


def _searched(monkeypatch, fitter, data, **options):
    """Whether the data are let through to the search."""
    judge = no_maximum.refuse_no_maximum

    class Reached(Exception):
        pass

    def judged(*args, **kwargs):
        judge(*args, **kwargs)
        raise Reached

    monkeypatch.setattr(_fit_skeleton, "refuse_no_maximum", judged)
    with pytest.raises((Reached, NoFiniteMaximumError)) as info:
        fitter.fit(Z=Z, **data, **options)
    return info.type is Reached


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", DATA)
def test_what_refuses_the_baseline_refuses_the_regression(name, kind):
    with pytest.raises(NoFiniteMaximumError) as alone:
        getattr(sp, name).fit(**DATA[name])
    with pytest.raises(NoFiniteMaximumError) as info:
        _fitter(kind, name).fit(Z=Z, **DATA[name])
    said = str(info.value)
    assert said.startswith(str(alone.value))
    assert "x and its tr both 1) raises it without end" in said
    assert said.endswith("at 0, each unit has that law.)")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", DATA)
def test_what_the_proof_does_not_cover_is_searched(monkeypatch, name, kind):
    def searched(data, **options):
        fitter = _fitter(kind, name)
        return _searched(monkeypatch, fitter, data, **options)

    # held at 0 is where the proof is; held elsewhere, or with a number of
    # the baseline held, it says nothing
    assert not searched(DATA[name], fixed={"coef_0": 0.0})
    assert searched(DATA[name], fixed={"coef_0": 0.5})
    held = {"Uniform": {"a": 0.5}, "GeneralizedGamma": {"sigma": 1.0}}
    held |= {"GeneralizedF": {"sigma": 1.0}, "ExpoWeibull": {"beta": 1.0}}
    assert searched(DATA[name], fixed=held[name])
    # a window that goes on after the failure, and an earlier failure in a
    # longer one
    later = {**DATA[name], "tr": [1.5, INF, INF, INF, INF]}
    assert searched(later)
    x = [0.5, 1.0, *DATA[name]["x"][2:]]
    assert searched({"x": x, "tr": [INF, 1.0, INF, INF, INF]})


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_other_baselines_are_searched(monkeypatch, name):
    assert _searched(monkeypatch, _fitter("PH", name), LATER)


@pytest.mark.parametrize("kind", ["PH", "PO"])
def test_the_regressions_own_likelihood_has_no_upper_limit(kind):
    # With the start of the uniform's support held ever closer to 1, the
    # best coefficient does no worse than 0, whose log-likelihood is by hand
    # that of five failures at a density of 1 / (10 - a), the first of them
    # given a failure by 1
    x = np.array(LATER["x"])
    best = []
    for gap in (0.1, 0.01, 0.001):
        start = 1.0 - gap
        model = _fitter(kind, "Uniform").fit(
            Z=Z, **LATER, fixed={"a": start, "b": 10.0}
        )
        width = 10.0 - start
        by_hand = -len(x) * np.log(width) - np.log(gap / width)
        assert -model.neg_ll() >= by_hand - 1e-9
        best.append(-model.neg_ll())
    np.testing.assert_allclose(np.diff(best), np.log(10), atol=0.05)
