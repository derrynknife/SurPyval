"""A least-squares fit is compared with the limits of its family.

The sum of squares can be lowest in a law that no member reaches (all of
the mass at one age, the same chance of failure at every age): the fit
then stopped somewhere, in silence. The limits are worked out here by
hand, and against members of each family far out on the way to them.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._edge_laws import least_squares_limit
from surpyval.utils.no_maximum import quiet_maximum_warnings

#: A unit withdrawn at 1, before failures at 2, 2 and 4. The plotted chance
#: of failure is 0 at 1, 1 - exp(-1/3 - 1/2) at 2 and 1 - exp(-11/6) at 4
WITHDRAWN = dict(x=[1, 2, 2, 4], c=[1, 0, 0, 0])
POINTS = (
    np.array([1.0, 2.0, 4.0]),
    np.array([0.0, 1 - np.exp(-5 / 6), 1 - np.exp(-11 / 6)]),
)


def _fit(dist, **data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(**data, how="MSE")
    return model, [str(w.message) for w in caught]


def _squares(model, points=POINTS):
    x, ff = points
    return float(np.sum((model.ff(x) - ff) ** 2))


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal])
def test_a_fit_no_better_than_a_limit_warns(dist):
    # All of the mass at 2 leaves only the point at 4: exp(-11/6)^2. The
    # Weibull returned 0.0369, with a shape of 2.1, and the Normal 0.02556
    model, caught = _fit(dist, **WITHDRAWN)
    assert len(caught) == 1
    assert "all of its mass is at 2 (0.0255615)" in caught[0]
    assert "No best least-squares fit was found" in caught[0]
    assert model.maximum == "not applicable"
    # The second search came as close to the limit as makes no difference
    assert _squares(model) == pytest.approx(np.exp(-11 / 3), rel=1e-5)


def test_the_limit_is_the_lowest_of_the_family():
    squares, what = least_squares_limit(sp.Weibull, *POINTS)
    assert squares == pytest.approx(np.exp(-11 / 3), rel=1e-12)
    assert what == "all of its mass is at 2"
    # Members ever steeper about 2, with the plotted chance at 2 itself
    for beta in (10.0, 100.0, 1000.0):
        alpha = 2 / (5 / 6) ** (1 / beta)
        member = sp.Weibull.from_params([alpha, beta])
        assert _squares(member) >= squares
    assert _squares(member) == pytest.approx(squares, rel=1e-9)


def test_the_flat_law_can_be_the_lowest():
    x, ff = np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.51, 0.49])
    squares, what = least_squares_limit(sp.Weibull, x, ff)
    assert squares == pytest.approx(2e-4, rel=1e-9)
    assert "is the same, 0.5, at every age" in what


def test_two_points_at_one_age_share_one_chance():
    # A jump plotted before and after: a law has one value there
    x, ff = np.array([1.0, 2.0, 2.0]), np.array([0.0, 0.2, 0.8])
    squares, _ = least_squares_limit(sp.Weibull, x, ff)
    assert squares == pytest.approx(2 * 0.3**2)


@pytest.mark.parametrize(
    "dist, params, what",
    [
        (sp.InverseGaussian, [1e12, 3.0], "the mean is infinite"),
        # alpha = sqrt(beta) / v
        (sp.BirnbaumSaunders, [1e6 / 1.3, 1e12], "half of the units never"),
        (sp.NegativeBinomial, [1e8, 1 / (1 + 2.5e-8)], "Poisson of x - 1"),
        (sp.BetaGeometric, [3e7, 7e7], "a Geometric"),
    ],
)
def test_a_simpler_law_is_a_limit_of_least_squares_too(dist, params, what):
    # Points on a member far out on the way to it: the limit fits them
    x = np.array([1.0, 2.0, 4.0, 9.0])
    ff = dist.from_params(params).ff(x)
    squares, found = least_squares_limit(dist, x, ff)
    assert squares < 1e-9
    assert what in found


def test_a_family_with_one_parameter_has_no_limit_listed():
    assert least_squares_limit(sp.Exponential, *POINTS) is None


@pytest.mark.parametrize(
    "dist, params",
    [
        (sp.Weibull, (50, 2.0)),
        (sp.LogNormal, (3.0, 0.6)),
        (sp.Gamma, (3.0, 0.06)),
        (sp.Gompertz, (0.03, 0.005)),
        (sp.InverseGaussian, (50.0, 150.0)),
    ],
)
def test_an_ordinary_fit_is_below_the_limits_and_silent(dist, params):
    x = dist.random(30, *params, random_state=1)
    _, caught = _fit(dist, x=x)
    assert caught == []


def test_a_fit_stuck_above_a_limit_is_searched_again():
    # The first search stopped at 0.558, above the limit's 0.0262; from the
    # maximum-likelihood fit it reaches 0.0193, the lowest there is
    x, c = [45.5, 46.7, 50.9, 52.5, 61.8], [0, 0, 1, 1, 1]
    points = np.array(x), 1 - np.exp(-np.cumsum([1 / 5, 1 / 4, 0, 0, 0]))
    limit, _ = least_squares_limit(sp.GumbelLEV, *points)
    assert limit == pytest.approx(0.026239, abs=1e-6)
    model, caught = _fit(sp.GumbelLEV, x=x, c=c)
    assert caught == []
    assert _squares(model, points) == pytest.approx(0.019257, abs=1e-6)


def test_a_refit_and_a_fixed_parameter_say_nothing():
    with quiet_maximum_warnings():
        assert _fit(sp.Weibull, **WITHDRAWN)[1] == []
    # The shape held, a Weibull cannot gather
    assert _fit(sp.Weibull, **WITHDRAWN, fixed={"beta": 2.0})[1] == []
