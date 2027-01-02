"""A probability plot of too few points to fix its line.

A line through one point has any slope, so a two-parameter family's shape
(or spread) is not in the data: ``Weibull.fit([10, 10, 10], how="MPP")``
gave a shape of 1, which nothing said was made up. The user's own fit is
refused; other methods still start from such a plot.
"""

import itertools

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.utils.no_maximum import NoFiniteMaximumError

LINES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
OFFSET = ["Weibull", "LogNormal", "LogLogistic"]


@pytest.mark.parametrize("dist", LINES)
@pytest.mark.parametrize(
    "data",
    [
        {"x": [10]},
        {"x": [10, 10, 10]},
        {"x": [10, 12, 12], "c": [0, 1, 1]},
        {"x": [10], "n": [5]},
    ],
)
@pytest.mark.parametrize("rr", ["x", "y"])
def test_one_failure_time_is_refused(dist, data, rr):
    message = r"needs failures at 2 or more distinct times, and has 1 \(at 10"
    with pytest.raises(NoFiniteMaximumError, match=message):
        getattr(surv, dist).fit(how="MPP", rr=rr, **data)


@pytest.mark.parametrize("dist", LINES)
def test_the_advice_holds(dist):
    """With a parameter held, maximum likelihood fits the same data."""
    dist = getattr(surv, dist)
    fixed = {dist.parameter_names[1]: 2.0}
    model = dist.fit([10, 12, 12], c=[0, 1, 1], fixed=fixed)
    assert np.all(np.isfinite(model.params)) and model.params[1] == 2.0


@pytest.mark.parametrize(
    "points, estimator",
    [
        ({}, surv.FlemingHarrington),  # the default
        ({"heuristic": "Nelson-Aalen"}, surv.NelsonAalen),
    ],
    ids=["default", "Nelson-Aalen"],
)
@pytest.mark.parametrize("dist", LINES)
def test_every_small_sample_is_refused_or_fits_its_points(
    dist, points, estimator
):
    """Refused exactly where one time fails; with two the line goes through
    both points."""
    dist = getattr(surv, dist)
    for c in itertools.product((0, 1), repeat=3):
        for x in itertools.combinations_with_replacement((2.0, 3.0, 7.0), 3):
            failed = {t for t, flag in zip(x, c) if flag == 0}
            if not failed:
                continue
            if len(failed) == 1:
                with pytest.raises(NoFiniteMaximumError, match="has 1"):
                    dist.fit(x, c=c, how="MPP", **points)
                continue
            model = dist.fit(x, c=c, how="MPP", **points)
            if len(failed) == 2:
                curve = estimator.fit(x, c=c)
                keep = curve.d > 0
                np.testing.assert_allclose(
                    model.ff(curve.x[keep]), 1 - curve.R[keep], rtol=1e-8
                )


@pytest.mark.parametrize("dist", OFFSET)
def test_an_offset_needs_a_third_time(dist):
    """Two points lie on a line whatever the offset, so any offset below
    the first fits them equally well."""
    dist = getattr(surv, dist)
    message = "3 or more distinct times, and has 2 .*without the offset"
    with pytest.raises(NoFiniteMaximumError, match=message):
        dist.fit([10, 12], how="MPP", offset=True)
    na = surv.NelsonAalen.fit([10, 12])
    for gamma in (0.0, 5.0, 9.0):
        shifted = dist.fit([10 - gamma, 12 - gamma], how="MPP")
        np.testing.assert_allclose(
            shifted.ff(na.x - gamma), 1 - na.R, rtol=1e-8
        )
    model = dist.fit([10, 12, 15], how="MPP", offset=True)
    assert model.gamma < 10


@pytest.mark.parametrize("dist", ["Exponential", "Rayleigh"])
def test_one_parameter_families(dist):
    """One point fixes a line through the origin; with an offset, two."""
    dist = getattr(surv, dist)
    model = dist.fit([10, 12, 12], c=[0, 1, 1], how="MPP")
    np.testing.assert_allclose(
        model.ff(10), 1 - surv.NelsonAalen.fit([10, 12, 12], [0, 1, 1]).R[0]
    )
    with pytest.raises(NoFiniteMaximumError, match="2 or more distinct"):
        dist.fit([10, 12, 12], c=[0, 1, 1], how="MPP", offset=True)
    assert dist.fit([10, 12], how="MPP", offset=True).gamma < 10


def test_a_heuristic_that_hides_a_failure_is_named():
    """Kaplan-Meier puts the last failure at a probability of 1, off the
    plot, and leaves one point of two."""
    message = "2 distinct failure times, but heuristic='Kaplan-Meier'"
    with pytest.raises(NoFiniteMaximumError, match=message):
        surv.Weibull.fit([10, 12], how="MPP", heuristic="Kaplan-Meier")
    model = surv.Weibull.fit([10, 12], how="MPP")
    assert model.params[1] > 1


def test_points_of_a_curve():
    with pytest.raises(NoFiniteMaximumError, match="has 1 "):
        surv.Weibull.fit_from_ecdf([10], [0.5])
    # 0 and 1 are not on the plot
    with pytest.raises(NoFiniteMaximumError, match="has 1 "):
        surv.Weibull.fit_from_ecdf([5, 10, 20], [0, 0.5, 1])
    with pytest.raises(NoFiniteMaximumError, match="has none"):
        surv.Weibull.fit_from_ecdf([5, 20], [0, 1])


def test_starting_points_still_work():
    """The plot of one failure time is where other fits start: with a
    parameter held, on inspections, and with a censored majority."""
    with starting_point():
        start = surv.Weibull.fit(
            [10, 10, 10], how="MPP", heuristic="Nelson-Aalen"
        ).params
    np.testing.assert_allclose(start, [10.0, 1.0])
    with pytest.raises(NoFiniteMaximumError):
        surv.Weibull.fit([10, 10, 10], how="MPP")

    # A Weibull of known shape has a closed form
    x, c = np.array([10.0, 12, 12]), [0, 1, 1]
    for beta in (0.5, 2.0, 4.0):
        model = surv.Weibull.fit(x, c=c, fixed={"beta": beta})
        alpha = np.sum(x**beta) ** (1 / beta)
        # (the search's own tolerance, 1e-4 of the gradient)
        np.testing.assert_allclose(model.params, [alpha, beta], rtol=1e-5)
    # Failed by 10 (3 of 5), and by 20 (4 of 5): the maximum is the law
    # through both shares, and no row has an exact failure time
    x, c, n = [10, 10, 20, 20], [-1, 1, -1, 1], [3, 2, 4, 1]
    for dist in LINES:
        model = getattr(surv, dist).fit(x, c=c, n=n)
        np.testing.assert_allclose(model.ff([10, 20]), [0.6, 0.8], rtol=1e-4)


def test_a_bootstrap_leaves_out_a_resample_with_one_failure_time():
    model = surv.Weibull.fit([3, 5, 9, 9], c=[0, 0, 1, 1], how="MPP")
    with pytest.warns(UserWarning, match="refits"):
        bounds = model.param_cb(
            "beta", method="bootstrap", n_boot=40, random_state=1
        )
    # (a made-up shape was exactly 1, and pulled the lower end to it)
    assert np.all(np.isfinite(bounds)) and not np.any(bounds == 1.0)
