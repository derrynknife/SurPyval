"""Additive hazards fits whose search stopped on its way: a second one from
there has its steps in the units of that place."""

import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate.regression._fit_skeleton import SearchVerdict
from surpyval.univariate.regression.additive_hazards import (
    additive_hazards_fitter as additive,
)

#: Ten units in three groups, seen in windows, with one coefficient held.
WINDOWS = {
    "x": [
        [14.163, 23.484],
        [0.854, 0.854],
        [48.116, 48.116],
        [288.009, 288.009],
        [0.118, 9.439],
        [112.746, 112.746],
        [80.866, 80.866],
        [29.709, 39.03],
        [32.347, 41.668],
        [6.989, 16.31],
    ],
    "tl": [8.1144, 0.2157, 31.702, 95.065, 0.0268, 23.789, 70.11, 21.527]
    + [23.274, 1.061],
    "tr": [49.997, 30.81, 106.218, 323.438, 66.92, 154.275, 107.547, 68.69]
    + [103.1, 63.005],
    "Z": np.eye(4)[[1, 0, 2, 3, 1, 3, 3, 1, 3, 2]][:, 1:],
    "c": [2, 0, 1, 1, 2, 1, 1, 2, 2, 2],
}


def test_a_search_that_stopped_on_its_way_is_made_again():
    # It ended 0.94 lower, and said that a coefficient of 0.024 grows without
    # bound.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.AH(sp.Gompertz).fit(**WINDOWS, fixed={"coef_0": 0.3})
    said = " ".join(str(w.message) for w in caught)
    assert model.neg_ll() < 13.8642
    assert "grow without bound" not in said
    assert "verified maximum" in said and model.maximum == "unverified"


def _named(limit):
    """A verdict that names the first of two parameters, of 3, as running
    off, for the function ``limit``."""

    def fun(p):
        return limit(p[0]) + (p[1] - 0.5 * p[0]) ** 2

    at = additive.np.array([3.0, 1.5])
    res = additive.OptimizeResult(x=at, fun=float(fun(at)))
    verdict = SearchVerdict(res, "no finite maximum", None, [0])
    return additive._if_it_goes_on(
        fun, verdict, [(0, 0)], 1.0, additive.np.ones(2)
    )


def test_a_coefficient_that_runs_off_has_to_go_on():
    # One that the likelihood falls past, by 0.09 at twice its value
    off = _named(lambda b: 0.01 * (b - 3.0) ** 2)
    assert off.maximum == "unverified" and off.runaway == []
    # One that it rises along, with the other's value to be found again
    assert _named(lambda b: additive.np.exp(-b)).runaway == [0]
    # And one at the edge of the model, past which nothing is known
    edge = _named(lambda b: additive.np.where(b > 4.0, additive.np.nan, 0.0))
    assert edge.runaway == [0]
