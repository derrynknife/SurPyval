"""A truncated mixture of two that would end "unverified", or barely
determined, is climbed from its data too (#2043).

The starts are two cuts of the lives into blocks, and both can lead to a
level stretch below a peak. The best pairs of a grid laid over the data are
climbed from there."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _mixture_starts
from surpyval.univariate.parametric.mixture_model import MixtureModel

XL = np.array([1.4, 115.4, 229.4, 343.4, 457.4, 1597.4])
BINS = {"xl": XL, "xr": XL + 114, "n": [169, 36, 14, 2, 1, 1], "tl": 1.4}


def _weibulls():
    """Exact lives of two Weibulls, seen past their 20% point."""
    p = (np.arange(1, 121) - 0.5) / 120
    x = np.r_[sp.Weibull.qf(p[:80], 8.0, 5.0), sp.Weibull.qf(p, 35.0, 5.0)]
    x = np.sort(x)
    tl = float(np.round(np.quantile(x, 0.2), 1))
    return {"x": x[x > tl], "tl": tl}


def _fitted(data, dist=sp.Weibull, m=2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MixtureModel.fit(dist=dist, m=m, **data)


def _own_neg_ll(model, data):
    """The likelihood of LogLogistic bins, written out here."""

    def cdf(t):
        parts = 1 / (
            1 + (model.params[:, 0] / t[:, None]) ** model.params[:, 1]
        )
        return parts @ model.w

    seen = cdf(data["xr"]) - cdf(data["xl"])
    beyond = 1 - cdf(np.array([data["tl"]]))[0]
    return -np.sum(np.asarray(data["n"]) * np.log(seen / beyond))


@pytest.mark.parametrize("unit", [1.0, 1e-6, 24.0, 1e7])
def test_the_highest_peak_known_is_reached_in_any_unit(unit):
    # It stopped at -176.9946, "unverified" or not by the processor and the
    # unit
    data = {
        k: v if k == "n" else np.multiply(v, unit) for k, v in BINS.items()
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = MixtureModel.fit(dist=sp.LogLogistic, m=2, **data)
    assert model.maximum == "not proven"
    assert model.log_likelihood == pytest.approx(-175.481211, abs=1e-5)
    assert _own_neg_ll(model, data) == pytest.approx(175.481211, abs=1e-5)
    order = np.argsort(model.params[:, 0])
    np.testing.assert_allclose(model.w[order], [0.80709, 0.19291], rtol=1e-3)
    np.testing.assert_allclose(
        model.params[order],
        [[6.804 * unit, 1.15600], [199.08 * unit, 5.9326]],
        rtol=1e-3,
    )


def _never(model, count):
    raise AssertionError("climbed from the grid")


def test_a_fit_that_is_not_improved_is_the_same_to_the_last_bit(monkeypatch):
    # (as if it were barely determined, so that the grid is climbed)
    data = _weibulls()
    before = _fitted(data)
    monkeypatch.setattr(MixtureModel, "_least_curved", lambda self: np.ones(5))
    model = _fitted(data)
    assert before.maximum == model.maximum == "local maximum"
    assert before._neg_ll == model._neg_ll
    np.testing.assert_array_equal(before.w, model.w)
    np.testing.assert_array_equal(before.params, model.params)


@pytest.mark.parametrize("case", ["verified", "untruncated", "three"])
def test_other_mixtures_have_no_grid(monkeypatch, case):
    monkeypatch.setattr(_mixture_starts, "two_component_starts", _never)
    data = _weibulls()
    if case == "verified":
        assert _fitted(data).maximum == "local maximum"
    elif case == "untruncated":
        _fitted({"x": data["x"]})
    else:
        _fitted(data, m=3)


def test_a_model_fitted_again_is_fitted_as_a_new_one():
    # What the last fit found does not decide whether the grid is climbed
    # (in a unit where the lower end passes for a maximum, if a level one)
    model = MixtureModel(sp.LogLogistic, 2)
    model.maximum = "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            xl=24 * XL, xr=24 * (XL + 114), n=BINS["n"], tl=24 * BINS["tl"]
        )
    assert model.log_likelihood == pytest.approx(-175.481211, abs=1e-5)


def _starting_at(monkeypatch, w, params):
    monkeypatch.setattr(
        _mixture_starts,
        "two_component_starts",
        lambda model, count: [(np.array(w), np.array(params))],
    )


def test_a_needle_on_a_few_exact_lives_does_not_replace_the_fit(monkeypatch):
    # Ordinary lives, and seven of them next to each other
    p = (np.arange(1, 81) - 0.5) / 80
    x = np.exp(3 + 0.8 * sp.Normal.qf(p, 0, 1))
    x = np.sort(np.r_[x[x > 6], 16 * (1 + 1e-4 * np.arange(7))])

    def fitted(unit=1.0):
        mu = np.log(unit)
        _starting_at(
            monkeypatch,
            [0.08, 0.92],
            [[np.log(16) + mu, 2e-4], [3 + mu, 0.8]],
        )
        with monkeypatch.context() as barely:
            barely.setattr(
                MixtureModel, "_least_curved", lambda self: np.ones(5)
            )
            return _fitted({"x": x * unit, "tl": 6 * unit}, sp.LogNormal)

    # The peak on the seven is 30 higher
    monkeypatch.setattr(_mixture_starts, "LEAST_WIDTH", 0.0)
    needle = fitted()
    assert needle.maximum == "local maximum"
    assert np.min(needle.params[:, 1]) < 1e-3
    monkeypatch.undo()
    # and is not taken, in any unit
    for unit in (1.0, 1e5):
        model = fitted(unit)
        assert model.maximum == "local maximum"
        assert np.min(model.params[:, 1]) > 0.1
        lower = model._neg_ll - len(x) * np.log(unit) - needle._neg_ll
        assert lower == pytest.approx(29.996, abs=0.01)


def test_the_width_is_not_asked_of_a_component_on_bins():
    model = MixtureModel(sp.Weibull, 2)
    model.w = np.array([0.5, 0.5])
    model.params = np.array([[10.0, 2.0], [30.0, 900.0]])
    edges = np.arange(5.0, 65.0, 5.0)
    bins = sp.SurpyvalData(xl=edges[:-1], xr=edges[1:], tl=5.0)
    exact = sp.SurpyvalData(x=edges[1:], tl=5.0)
    for data, needle in ((bins, False), (exact, True)):
        model.data = data
        assert _mixture_starts.narrow(model) is needle
    # One of 1/50 of the range, on the logs, is the least
    width = np.log(60.0 / 10.0) / 50
    at = np.log(np.log(10) / -np.log(0.9))
    for share, needle in ((1.01, False), (0.99, True)):
        model.params[1, 1] = at / (share * width)
        assert _mixture_starts.narrow(model) is needle


def test_a_component_on_one_bin_does_not_replace_the_fit(monkeypatch):
    # Inside a bin any needle is as likely as any other: a point mass,
    # which a fit says has no finite maximum
    before = _fitted(BINS, sp.LogLogistic)
    _starting_at(monkeypatch, [0.9, 0.1], [[60.0, 1.2], [286.4, 5000.0]])
    model = _fitted(BINS, sp.LogLogistic)
    assert model.maximum != "no finite maximum"
    assert np.max(model.params[:, 1]) < 100
    assert model._neg_ll >= before._neg_ll - 1e-6


@pytest.mark.parametrize("dist", ["Weibull", "Gamma", "LogNormal", "Normal"])
def test_the_grids_components_are_the_members_fitted_to_its_lives(dist):
    # Those about one centre are found from those about another: exactly
    # as if each had been fitted
    dist = getattr(sp, dist)
    logs = dist.support[0] == 0
    params, places = _mixture_starts._components(dist, 1.0, 5.0)
    assert len(params) == 45
    for k in (0, 7, 22, 44):
        i, j = places[k]
        centre = 1.0 + 4.0 * (-0.25 + 1.5 * i / 8)
        width = _mixture_starts._WIDTHS[j]
        lives = centre + 2.0 * width * _mixture_starts._QUANTILES
        fit = dist.fit(np.exp(lives) if logs else lives)
        np.testing.assert_allclose(params[k], fit.params, rtol=1e-6)


def test_the_starts_are_the_most_likely_pairs_and_apart():
    model = MixtureModel(sp.LogLogistic, 2)
    model.data = sp.SurpyvalData(**BINS)
    model._truncated = True
    starts = _mixture_starts.two_component_starts(model, 4)
    assert len(starts) == 4
    values = [model.neg_ll_of(w, params) for w, params in starts]
    assert values == sorted(values)
    # The first is by the peak that no cut of the lives leads to
    assert values[0] < 176.99
    for w, params in starts:
        assert w.sum() == pytest.approx(1.0) and np.all(w > 0)


def test_many_rows_are_scored_on_a_few():
    rng = np.random.default_rng(2043)
    x = np.sort(sp.Weibull.qf(rng.uniform(size=5000), 10.0, 2.0))
    data = sp.SurpyvalData(x=x, n=np.arange(1, 5001) % 3 + 1, tl=0.0)
    few = _mixture_starts._fewer_rows(data)
    assert len(few.x) <= 300
    assert np.sum(few.n) == 300
    # (as the units lie: their quantiles are the data's)
    for q in (0.1, 0.5, 0.9):
        at = np.searchsorted(np.cumsum(data.n), q * np.sum(data.n))
        assert few.x[int(q * 300)] == pytest.approx(x[at], rel=0.02)


def test_a_family_that_cannot_make_the_grid_is_fitted_as_before():
    # Counts: the pseudo-lives are not whole numbers
    x = np.repeat([1, 2, 3, 4, 5, 6, 9, 10, 11], [9, 8, 7, 5, 3, 2, 4, 5, 3])
    model = MixtureModel(sp.Poisson, 2)
    model.data = sp.SurpyvalData(x=x, tl=0)
    assert _mixture_starts.two_component_starts(model, 2) == []
