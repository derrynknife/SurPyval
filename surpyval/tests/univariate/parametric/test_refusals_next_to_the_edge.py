"""Data are refused where they leave no maximum, by the sign of one number
(#2353). A sample a hair on the other side has a maximum: it is refused only
where the number is past the edge by more than its rounding, or exactly. Each
sample stands beside one on the other side; the signs were worked out in
fractions, or to 50 digits."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.utils.no_maximum import NoFiniteMaximumError

HAIR = 2.0**-42


def said(dist, x, c, n, **options):
    """What the data say: "refused", "a maximum" or "to beat" a limit."""
    dist = getattr(sp, dist)
    answer = read_data(dist, sp.SurpyvalData(x, c, n), **options)
    if answer.refusal is None:
        # and the fit is made
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dist.fit(x, c, n, **options)
        return "a maximum" if answer.limit is None else "to beat"
    with pytest.raises(NoFiniteMaximumError):
        dist.fit(x, c, n, **options)
    return "refused"


@pytest.mark.parametrize(
    "family, running, says",
    [
        # (the slope at the edge: 2.6e-11, 7.9e-13 and -2.6e-12)
        ("InverseGaussian", 4.727007541270556, "to beat"),
        ("InverseGaussian", 4.727007541316407, "to beat"),
        ("InverseGaussian", 4.727007541322554, "to beat"),
        ("InverseGaussian", 4.7270074, "a maximum"),
        ("InverseGaussian", 4.7270077, "refused"),
        # (6.4e-9, 6.4e-12 and -6.4e-12)
        ("BirnbaumSaunders", 10.493819859895176, "a maximum"),
        ("BirnbaumSaunders", 10.493819870378502, "to beat"),
        ("BirnbaumSaunders", 10.493819870399491, "to beat"),
        ("BirnbaumSaunders", 10.4938199, "refused"),
    ],
)
def test_the_slope_from_a_simpler_law(family, running, says):
    x, n = [1.0, 2.0, 3.0, running], [1, 1, 1, 5]
    assert said(family, x, [0, 0, 0, 1], n) == says


@pytest.mark.parametrize("more, says", [(1, "a maximum"), (0, "refused")])
def test_the_variance_of_counts(more, says):
    """In whole numbers the variance is above the mean by 4000002 parts in
    8e12, and below it."""
    n = [2002001 + more, 2000, 2000001]
    assert said("NegativeBinomial", [1, 2, 3], [0, 0, 0], n) == says


@pytest.mark.parametrize("family", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize(
    "n, says",
    [
        # The share found failed at the first age, less that over both ages,
        # times the units squared: -1, 1 and 0
        ([10**7, 10**7 + 1, 10**7 + 1, 10**7 + 2], "a maximum"),
        ([10**7 + 1, 10**7 + 2, 10**7, 10**7 + 1], "refused"),
        ([10**7] * 4, "refused"),
    ],
)
def test_the_share_at_the_youngest_age(family, n, says):
    c = [-1, 1, -1, 1]
    assert said(family, [1, 1, 2, 2], c, n, lfp=True) == says


@pytest.mark.parametrize(
    "hair, says", [(HAIR, "a maximum"), (0, "refused"), (-HAIR, "refused")]
)
def test_the_mean_age_of_those_found_failed(hair, says):
    c, n = [-1, -1, 1, 1], [1, 1, 1, 1]
    for family in ("Weibull", "LogNormal", "Gamma"):
        x = [1.0, 16.0 * (1 + hair), 2.0, 8.0]
        assert said(family, x, c, n) == says
    x = [2.0, 8 + 16 * hair, 4.0, 6.0]
    assert said("Normal", x, c, n) == says
    assert said("Normal", x, c, n, fixed={"mu": 1.0}) == says


@pytest.mark.parametrize("unit", [1.0, 1e-15, 0.7, 1e9])
def test_a_tie_to_the_last_place_of_the_ages(unit):
    """An age is known to its last place: 0.3 and 0.7 are as far from 0.5 as
    each other, though the numbers nearest to them are not, and a tie is one
    in every unit. A thousand places off it is none."""
    assert said("Beta", [0.7, 0.3, 0.5], [1, 1, -1], [1, 1, 2]) == "refused"
    c, n = [-1, -1, 1], [1, 1, 1]
    tie = np.array([0.1, 0.3, 0.2]) * unit
    assert said("Normal", tie, c, n) == "refused"
    assert said("Weibull", np.array([1.0, 9, 3]) * unit, c, n) == "refused"
    off = tie * [1, 1 + HAIR, 1]
    assert said("Normal", off, c, n) == "a maximum"
    assert said("Normal", tie * [1, 1 - HAIR, 1], c, n) == "refused"


def test_weights_that_are_not_whole():
    """Within rounding of level nothing is said, whatever the side."""
    x, c = np.array([1.0, 1, 2, 2]), np.array([-1, 1, -1, 1])
    for off, refusal in ((0, False), (1e-16, False), (1e-3, True)):
        w = np.array([0.1 + off, 0.1, 0.3, 0.3])
        data = sp.SurpyvalData(x, c, w=w)
        answer = read_data(sp.Exponential, data, lfp=True)
        assert (answer.refusal is not None) == refusal
        assert answer.limit is not None


def test_one_step_is_the_best_law_only_exactly():
    """A limited share, with the shares found failed at three ages that rise,
    or fall, by one part in 4e7 from each to the next."""
    x, c, n = [1.0, 1.0, 2.0, 2.0, 4.0, 4.0], [-1, 1] * 3, 10**7
    rising = [n, n + 1, n + 1, n + 2, n + 2, n + 3]
    falling = [n + 2, n + 3, n + 1, n + 2, n, n + 1]
    assert said("Weibull", x, c, rising, lfp=True) == "to beat"
    assert said("Weibull", x, c, falling, lfp=True) == "refused"


@pytest.mark.parametrize("n", [10**7, 10**8, 10**10])
@pytest.mark.parametrize("before", [1, 7])
def test_one_step_with_units_running_before_it(n, before):
    """Their chance is 1, and their count a sum of the comparison: it was
    rounded, and the rising shares refused from 1e8 units on."""
    x, c = [1.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0], [1] + [-1, 1] * 3
    rising = [before, n, n + 1, n + 1, n + 2, n + 2, n + 3]
    falling = [before, n + 2, n + 3, n + 1, n + 2, n, n + 1]
    for counts, refused in ((rising, False), (falling, True)):
        data = sp.SurpyvalData(x, c, counts)
        answer = read_data(sp.Weibull, data, lfp=True)
        assert (answer.refusal is not None) == refused


@pytest.mark.parametrize(
    "running, n",
    [
        # (the slope is 2e-16, and 1.1e-15: the rounded terms are opposite)
        (4.082654344919986, [1, 1]),
        (3.0750086246590858, [2, 3]),
    ],
)
def test_terms_that_cancel_are_no_proof(running, n):
    x, c = [1.0, running], [0, 1]
    assert said("InverseGaussian", x, c, n) == "to beat"
