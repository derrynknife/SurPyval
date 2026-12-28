"""Fleming-Harrington is the default plotting position (#2511).

``fit(how="MPP")`` and the probability plots use it, in place of
Nelson-Aalen, which was the default before v0.37. The two are the same
without tied failures. What must stay: the starting values of the searches
(they name Nelson-Aalen), a saved model that does not say its points, and
code that names ``heuristic="Nelson-Aalen"`` with another method.
"""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._bootstrap import _method_options
from surpyval.univariate.parametric.mixture_model import MixtureModel
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter
from surpyval.utils.surpyval_data import SurpyvalData

FH, NA = "Fleming-Harrington", "Nelson-Aalen"

# The issue's data: 2,000 failures at six inspections
X = [4, 8, 12, 16, 20, 24]
N = [296, 696, 634, 295, 68, 11]

TIED = np.array([2.0, 2, 3, 3, 3, 5, 5, 7, 7, 7, 7, 9, 9, 12, 12])
UNTIED = np.array([1.2, 2.1, 2.9, 3.4, 4.8, 5.5, 6.1, 7.7, 9.3, 12.4])

FAMILIES = [
    "Weibull",
    "Exponential",
    "Rayleigh",
    "Normal",
    "LogNormal",
    "Logistic",
    "LogLogistic",
    "Gumbel",
    "GumbelLEV",
    "Uniform",
]
KINDS = {
    "plain": {},
    "censored": {"c": np.arange(TIED.size) % 4 == 1},
    "counts": {"n": 1 + np.arange(TIED.size) % 3},
    "late entry": {"tl": np.where(np.arange(TIED.size) % 2, 1.0, 0.5)},
}


def _fit(family, x, **options):
    if "c" in options:
        options["c"] = options["c"].astype(int)
    return getattr(sp, family).fit(x, how="MPP", **options)


def test_the_issues_numbers():
    default = sp.Weibull.fit(X, n=N, how="MPP").params
    assert default == pytest.approx([9.371, 2.188], abs=6e-4)
    former = sp.Weibull.fit(X, n=N, how="MPP", heuristic=NA).params
    assert former == pytest.approx([11.191, 1.821], abs=6e-4)


def test_every_signature_has_the_default():
    seen = 0
    for name in dir(sp):
        one = getattr(sp, name)
        if not isinstance(one, ParametricFitter):
            continue
        for method in ("fit", "fit_from_surpyval_data", "mpp"):
            function = getattr(one, method, None)
            if function is None:
                continue
            option = inspect.signature(function).parameters.get("heuristic")
            if option is not None:
                assert option.default == FH, (name, method)
                seen += 1
    assert seen > 20
    for one in (Parametric, MixtureModel):
        for method in (one.plot, one.get_plot_data):
            option = inspect.signature(method).parameters["heuristic"]
            assert option.default == FH


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("family", FAMILIES)
def test_the_default_is_the_named_fit(family, kind):
    options = KINDS[kind]
    default = _fit(family, TIED, **options)
    named = _fit(family, TIED, heuristic=FH, **options)
    former = _fit(family, TIED, heuristic=NA, **options)
    assert np.array_equal(default.params, named.params)
    assert not np.allclose(default.params, former.params, rtol=1e-4)


@pytest.mark.parametrize("family", FAMILIES)
def test_without_ties_nothing_moves(family):
    default = _fit(family, UNTIED)
    former = _fit(family, UNTIED, heuristic=NA)
    assert default.params == pytest.approx(former.params, rel=1e-9)


def test_the_fit_does_not_depend_on_how_ties_are_pulled_apart():
    """Theorem 36 of docs/proofs/nonparametric.rst, on the whole line: the
    last of the failures pulled apart carries the point of the tie."""
    apart = TIED + 1e-9 * np.arange(TIED.size)
    whole = sp.Weibull.fit(TIED, how="MPP").get_plot_data()
    pulled = sp.Weibull.fit(apart, how="MPP").get_plot_data()
    last = np.r_[np.diff(TIED) > 0, True]
    assert whole["F"] == pytest.approx(pulled["F"][last], rel=1e-12)


def test_a_plot_shows_the_points_its_line_was_fitted_to():
    model = sp.Weibull.fit(TIED, how="MPP")
    shown = model.get_plot_data()
    line = np.polyfit(
        np.log(shown["x_"]), np.log(-np.log1p(-np.asarray(shown["F"]))), 1
    )
    alpha, beta = model.params
    assert line == pytest.approx([beta, -beta * np.log(alpha)], rel=1e-9)
    ax = model.plot()
    plt.close(ax.figure)


def test_a_weighted_plot_has_the_default_points():
    """A weighted fit is by maximum likelihood; its plot has positions."""
    w = 1 + (np.arange(TIED.size) % 3) / 2
    model = sp.Weibull.fit(TIED, w=w)
    default = model.get_plot_data()
    assert np.array_equal(default["F"], model.get_plot_data(heuristic=FH)["F"])
    former = model.get_plot_data(heuristic=NA)["F"]
    assert np.all(np.asarray(default["F"]) > former)


@pytest.mark.parametrize(
    "family", ["Weibull", "Normal", "Logistic", "LogLogistic", "Gumbel"]
)
def test_the_search_starts_where_it_did(family):
    former = _fit(family, TIED, heuristic=NA).params
    fitter = getattr(sp, family)
    data = SurpyvalData(TIED)
    start = fitter._parameter_initialiser(data)
    assert np.array_equal(start, former)


def test_the_search_of_the_expo_weibull_starts_where_it_did():
    mu, sigma = sp.Gumbel.fit(np.log(TIED), how="MPP", heuristic=NA).params
    c, n = np.zeros(TIED.size, dtype=int), np.ones(TIED.size, dtype=int)
    start = sp.ExpoWeibull._gumbel_seed(TIED, c, n, refine=False)
    assert start == pytest.approx((np.exp(mu), 1 / sigma), rel=1e-12)


@pytest.mark.parametrize("name", [FH, NA, "nelson-aalen"])
@pytest.mark.parametrize("how", ["MLE", "MPS", "MSE", "MOM"])
def test_either_default_named_with_another_method_is_taken(how, name):
    named = sp.Weibull.fit(UNTIED, how=how, heuristic=name)
    plain = sp.Weibull.fit(UNTIED, how=how)
    assert np.array_equal(named.params, plain.params)


@pytest.mark.parametrize("name", [None, FH, NA])
def test_a_saved_fit_says_its_points(name):
    options = {} if name is None else {"heuristic": name}
    model = sp.Weibull.fit(TIED, how="MPP", **options)
    saved = model.to_dict(with_data=True)
    assert saved["mpp_options"]["heuristic"] == (name or FH)
    restored = sp.from_dict(saved)
    assert _method_options(restored)["heuristic"] == (name or FH)


def test_a_saved_fit_that_does_not_say_was_nelson_aalens():
    model = sp.Weibull.fit(TIED, how="MPP", heuristic=NA)
    saved = model.to_dict(with_data=True)
    del saved["mpp_options"]
    old = sp.from_dict(saved)
    assert _method_options(old)["heuristic"] == NA
    options = {"method": "bootstrap", "n_boot": 50, "random_state": 1}
    assert np.array_equal(
        old.quantile_cb(0.1, **options), model.quantile_cb(0.1, **options)
    )
    default = sp.Weibull.fit(TIED, how="MPP")
    assert not np.array_equal(
        old.quantile_cb(0.1, **options), default.quantile_cb(0.1, **options)
    )
