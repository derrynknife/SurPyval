"""Fits by spacings to data seen in one window: the likelihood of made up
rows, whose highest peak is found and proven
(``fitters.spacings_in_a_window``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._other_peaks import OtherPeak
from surpyval.univariate.parametric.fitters import mps as mps_module
from surpyval.univariate.parametric.fitters import (
    spacings_in_a_window as windowed,
)

INF = float("inf")
FIVE = ("Weibull", "Gumbel", "GumbelLEV", "Normal", "LogNormal")
X = np.array([3.0, 5.0, 8.0, 9.0, 14.0])
WINDOWS = [(2.0, INF), (-INF, 20.0), (2.0, 20.0)]


def limits(window):
    return {k: v for k, v in zip(("tl", "tr"), window) if np.isfinite(v)}


@pytest.mark.parametrize("law", (*FIVE, "Gamma", "Logistic"))
@pytest.mark.parametrize("window", WINDOWS)
def test_the_product_is_the_likelihood_of_the_made_up_rows(law, window):
    """Theorem 6, with ties, units running and units found failed."""
    dist = getattr(sp, law)
    x = np.array([3.0, 5.0, 6.0, 8.0, 9.0, 14.0])
    c, n = np.array([0, 0, -1, 1, 0, 0]), np.array([1, 3, 2, 4, 1, 2])
    rows = windowed.made_up_rows(x, c, n, window)
    params = [9.0, 1.7] if dist.support[0] == 0 else [7.0, 3.0]
    if law == "LogNormal":
        params = [2.0, 0.7]
    own = n.sum() * dist.neg_mean_D(x, c, n, *window, *params)
    known = dist._neg_ll_func(rows, *params, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(own, known, rtol=1e-10)


@pytest.mark.parametrize("law", FIVE)
@pytest.mark.parametrize("window", WINDOWS)
def test_the_highest_is_proven_and_no_search_is_higher(
    law, window, monkeypatch
):
    if window == WINDOWS[2] and law in ("Gumbel", "GumbelLEV", "Normal"):
        pytest.skip("these ages have no best answer in both windows")
    dist = getattr(sp, law)
    model = dist.fit(X, how="MPS", **limits(window))
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.optimizer == "every peak"
    assert model.other_peaks == []
    monkeypatch.setattr(mps_module, "_highest_in_a_window", lambda *a: None)
    known = dist.fit(X, how="MPS", **limits(window))
    assert known.maximum == "not applicable"
    assert model.res.fun <= known.res.fun + 1e-9
    np.testing.assert_allclose(model.params, known.params, rtol=1e-3)


def test_what_is_not_looked_for_is_searched():
    held = sp.Weibull.fit(X, how="MPS", tl=2.0, fixed={"beta": 1.5})
    moved = sp.Weibull.fit(X, how="MPS", tl=2.0, offset=True)
    other = sp.Gamma.fit(X, how="MPS", tl=2.0)
    for model in (held, moved, other):
        assert model.maximum == "not applicable"
        assert model.optimizer != "every peak"


@pytest.mark.parametrize("law", ["Gumbel", "GumbelLEV", "Normal", "Logistic"])
def test_a_product_with_no_highest_point_says_so(law):
    """The GumbelLEV of these ages ran off in silence (#2425)."""
    dist = getattr(sp, law)
    with pytest.warns(UserWarning) as said:
        model = dist.fit(X, how="MPS", tl=2.0, tr=20.0)
    assert len(said) == 1
    message = str(said[0].message)
    assert message.startswith("No finite maximum: ")
    assert "product of spacings keeps increasing" in message
    assert model.maximum == "no finite maximum"
    assert model.maximum_gap is None and model.other_peaks == []
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "no finite maximum"
    with pytest.warns(UserWarning, match="product of spacings has no finite"):
        model.cb(5.0, method="bootstrap", n_boot=10, random_state=1)


def test_a_peak_above_the_limit_is_not_said_to_run_off(monkeypatch):
    """Whatever the likelihood's search says of the made up rows."""
    monkeypatch.setattr(
        mps_module,
        "solve_in_a_window",
        lambda *args: windowed.Windowed(
            np.full(2, np.nan), -11.3, None, (), "a law"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0, tr=20.0)
    assert model.maximum == "not applicable"


def test_a_near_second_peak_is_told_in_the_words_of_the_measure(monkeypatch):
    real = mps_module.solve_in_a_window

    def two(below):
        other = OtherPeak(np.array([20.0, 0.5]), below)
        return lambda *args: real(*args)._replace(other_peaks=(other,))

    monkeypatch.setattr(mps_module, "solve_in_a_window", two(1.5))
    with pytest.warns(UserWarning) as said:
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert len(said) == 1
    message = str(said[0].message)
    assert "the product of spacings has another peak at alpha = 20" in message
    assert "whose log is only 1.5 lower" in message
    assert "likelihood region" not in message
    assert [peak.below for peak in model.other_peaks] == [1.5]
    # (the likelihood's rule: a fall of 3 in the log is far enough)
    monkeypatch.setattr(mps_module, "solve_in_a_window", two(3.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(X, how="MPS", tl=2.0)


def test_a_bootstrap_only_searches(monkeypatch):
    """What the fits on the way say nobody reads."""
    model = sp.Weibull.fit(X, how="MPS", tl=2.0)

    def none(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(mps_module, "solve_in_a_window", none)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.cb(5.0, method="bootstrap", n_boot=20, random_state=1)
    assert np.all(np.isfinite(found))


def test_a_higher_peak_than_the_search_found_is_taken(monkeypatch):
    """One that is not proven the highest is a better start all the same."""
    real = mps_module.solve_in_a_window
    monkeypatch.setattr(
        mps_module,
        "solve_in_a_window",
        lambda *args: real(*args)._replace(gap=None),
    )
    best = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert best.optimizer != "every peak"
    minimise = mps_module.fallback_minimize

    def short(*args, **kwargs):
        res = minimise(*args, **kwargs)
        res.x = res.x + 0.5
        res.fun = float(args[0](res.x, *args[2]))
        return res

    monkeypatch.setattr(mps_module, "fallback_minimize", short)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert model.optimizer == "every peak"
    assert model.maximum == "not applicable"
    np.testing.assert_allclose(model.params, best.params, rtol=1e-4)
