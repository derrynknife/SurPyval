"""A truncated mixture far from its data is no answer to them (#2043).

A life that no component explains has its log-likelihood floored, and the
probability of its truncation window, which is divided out of it, had no
floor. Far out a life was so more likely than the window it lies in: fits
came back with a log-likelihood of 0 to 7e23, one after eight minutes."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.mixture_model import (
    LOG_FLOOR,
    MixtureModel,
)

EDGES = 21.32 + 30.65 * np.arange(9)
BINS = {
    "xl": EDGES[:-1],
    "xr": EDGES[1:],
    "n": [15, 17, 26, 13, 6, 1, 1, 1],
    "tl": 21.32,
}


def _model(dist, data):
    model = MixtureModel(dist, 2)
    model.data = sp.SurpyvalData(**data)
    model._truncated = True
    return model


def test_the_search_does_not_run_after_an_impossible_likelihood(monkeypatch):
    # It stepped out to parameters of 1e13 and more, and stopped there at
    # its limit of 15,000 likelihoods, at a log-likelihood of 1e21
    asked = []
    neg_ll_of = MixtureModel.neg_ll_of

    def counted(self, w, params):
        asked.append(None)
        return neg_ll_of(self, w, params)

    monkeypatch.setattr(MixtureModel, "neg_ll_of", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MixtureModel.fit(dist=sp.Gamma, m=2, **BINS)
    assert len(asked) < 5000
    # The probabilities of the bins, given the window, are below 1
    assert model.log_likelihood < 0
    assert np.max(np.abs(model.params)) < 1e6
    # and it is as likely as one distribution, which it holds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = sp.Gamma.fit(**BINS)
    assert model.neg_ll() <= single.neg_ll() + 1e-3


FAR = {
    "Gamma": [[1.0e12, 2.0e12], [4.7e12, 2.0e13]],
    "Weibull": [[1e-6, 9.0], [1e-7, 8.0]],
    "LogNormal": [[-1.2, 1e-10], [-0.39, 1e-10]],
}


@pytest.mark.parametrize("name", FAR)
@pytest.mark.parametrize("kind", ["bins", "lives"])
def test_a_mixture_with_nothing_in_the_window_is_the_floor(name, kind):
    n = np.asarray(BINS["n"])
    data = BINS if kind == "bins" else {"x": EDGES[1:], "n": n, "tl": 21.32}
    model = _model(getattr(sp, name), data)
    w, params = np.array([0.4, 0.6]), np.array(FAR[name])
    # The first bin starts at the entry, 21.32, and a unit running there is as
    # good as sure to fail in it: its chance is 1 - exp(-R) with R the rise of
    # the cumulative hazard from 21.32 to 51.97. With 50 digits R is at least
    # 2.7e69 for the Weibulls here, 3.4e20 for the LogNormals and 5.9e13 for
    # the Gammas, so the log of the chance is 0 and not the floor. (To the
    # start of any other bin next to nothing gets.)
    unexplained = n[1:].sum() if kind == "bins" else n.sum()
    assert model.neg_ll_of(w, params) == pytest.approx(
        -LOG_FLOOR * unexplained
    )


@pytest.mark.parametrize("mean", [-1e10, -1e19])
def test_lives_that_no_component_explains_are_not_likely(mean):
    """The density and the survival to the entry were two numbers of 1e38,
    and what was left of their difference a log-likelihood of 1e26."""
    x = np.array([17.0, 20.0, 26.0, 40.0])
    model = _model(sp.Normal, {"x": x, "tl": 16.0})
    params = np.array([[mean, 0.1], [1.1 * mean, 0.1]])
    ours = model.neg_ll_of(np.array([0.5, 0.5]), params)
    assert ours == pytest.approx(-LOG_FLOOR * 4)


def test_a_mixture_that_explains_a_life_is_as_it_was():
    # The lives by the package's functions, given the window, whatever share
    # of a component lies in it
    model = _model(sp.Weibull, BINS)
    for params in ([[60, 1.5], [110, 4]], [[60, 1.5], [1e-3, 3]]):
        w, params = np.array([0.3, 0.7]), np.array(params, dtype=float)

        def cdf(t):
            return w @ np.array([sp.Weibull.ff(t, *p) for p in params])

        seen = (cdf(BINS["xr"]) - cdf(BINS["xl"])) / (
            1 - cdf(np.array([BINS["tl"]]))
        )
        want = -np.sum(np.asarray(BINS["n"]) * np.log(seen))
        assert model.neg_ll_of(w, params) == pytest.approx(want, rel=1e-10)


def test_only_a_life_and_its_window_both_unexplained_are_lost():
    rows = np.array([LOG_FLOOR] * 4 + [LOG_FLOOR + 5, -3.0])
    windows = np.array([-0.2, 0.98 * LOG_FLOOR, LOG_FLOOR, -4e14, -4e14, -0.2])
    lost = MixtureModel._windows_lost(rows, windows)
    np.testing.assert_array_equal(
        lost, [False, False, True, True, False, False]
    )
