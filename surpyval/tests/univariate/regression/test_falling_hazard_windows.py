"""Windows that hold next to none of the units, under a hazard that falls
steeply within them: their chance was taken from the hazard in the middle,
and a log-likelihood of chances alone was above 0."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

import surpyval as sp
from surpyval.univariate.regression._likelihood import log_window


def of_law(dist, params):
    return lambda name: lambda x, rows: getattr(dist, name)(x, *params)


@pytest.mark.parametrize(
    "shape, rate, low, high",
    [
        (-6.0, 1e-13, 6.0, 15.0),
        (-6.0, 1e-13, 6.0, 6.5),
        (-0.5, 0.1, 40.0, 45.0),
        (-0.5, 0.1, 40.0, 80.0),
        (-0.3, 2.0, 70.0, 700.0),
        (-3.0, 1e-13, 6.0, 151.0),
    ],
)
def test_the_chance_and_its_slopes_against_60_digits(shape, rate, low, high):
    mpmath = pytest.importorskip("mpmath")
    M = mpmath.mpf

    def exactly(a, b):
        since, until = (b / a * mpmath.expm1(a * M(t)) for t in (low, high))
        return -since + mpmath.log(-mpmath.expm1(since - until))

    def ours(p):
        ends = np.array([low]), np.array([high])
        return anp.sum(log_window(*ends, of_law(sp.Gompertz, p), 0.0))

    p = np.array([shape, rate])
    with mpmath.workdps(60):
        a, b = M(shape), M(rate)
        right = float(exactly(a, b))
        slopes = [
            float(mpmath.diff(lambda v: exactly(v, b), a)),
            float(mpmath.diff(lambda v: exactly(a, v), b, h=b * M(10) ** -20)),
        ]
    assert ours(p) == pytest.approx(right, rel=1e-10)
    assert grad(ours)(p) == pytest.approx(slopes, rel=1e-8)


def test_a_hazard_that_hardly_changes_is_taken_as_it_was():
    """To the last bit: a Weibull of shape 1 across a short window."""
    low, high = np.array([50.0]), np.array([50.0 + 1e-9])
    law = of_law(sp.Weibull, (10.0, 1.0))
    middle = np.sqrt(low) * np.sqrt(high)
    gap = law("hf")(middle, None) * middle * np.log1p((high - low) / low)
    right = law("log_sf")(low, None) + np.log(-np.expm1(-gap))
    assert log_window(low, high, law, 0.0) == right


def test_the_log_likelihood_of_chances_is_not_above_0():
    x, c = [36.0, 7.0, 61.0, 4.5], [1, -1, -1, -1]
    tl, tr = [0.0, 0.5, 6.0, 0.3], [np.inf, 15.0, 151.0, 11.0]
    Z = np.array([[0.1], [-0.7], [0.3], [0.4]])
    fitter = sp.PH(sp.Gompertz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z=Z, c=c, tl=tl, tr=tr)
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(0.0, abs=1e-6)
    assert model.aic() == pytest.approx(6.0, abs=1e-5)
    for shape in (-1.0, -3.0, -6.0):
        assert fitter.neg_ll(model.data, shape, 8.4e-14, 0.0) >= -1e-10


def test_a_fit_with_units_seen_to_fail_late():
    """60 units watched from 0, and 15 known only as they failed between 60
    and 65: the shape was -0.292, and nothing warned."""
    rng = np.random.default_rng([289, 0])
    Z = rng.integers(0, 2, 75).astype(float)
    left = 1 + 0.3 * np.log(rng.random(60)) / (0.2 * np.exp(0.4 * Z[:60]))
    life = np.where(left > 0, np.log(np.maximum(left, 1e-300)) / -0.3, np.inf)
    end = rng.uniform(5, 15, 60)
    late = 60 + np.log(1 - rng.random(15) * (1 - np.exp(-1.5))) / -0.3
    x = np.round(np.r_[np.minimum(life, end), late], 3)
    c = np.r_[life > end, np.zeros(15)].astype(int)
    tl = np.repeat([0.0, 60.0], [60, 15])
    tr = np.repeat([np.inf, 65.0], [60, 15])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.PH(sp.Gompertz).fit(x, Z=Z[:, None], c=c, tl=tl, tr=tr)
    assert model.params == pytest.approx([-0.25204, 0.2856, 0.37543], abs=1e-4)

    def exactly(shape, rate, coef):
        """By the closed form, each chance from the hazard's start on."""
        phi = rate * np.exp(coef * Z)
        gone = phi / shape * np.expm1(shape * (x - tl)) * np.exp(shape * tl)
        row = -gone + np.where(c == 0, np.log(phi) + shape * x, 0.0)
        wide = np.where(np.isfinite(tr), tr - tl, 0.0)
        window = phi / shape * np.expm1(shape * wide) * np.exp(shape * tl)
        ends = np.isfinite(tr)
        return -np.sum(row) + np.sum(np.log(-np.expm1(-window[ends])))

    assert model.neg_ll() == pytest.approx(exactly(*model.params), abs=1e-8)
