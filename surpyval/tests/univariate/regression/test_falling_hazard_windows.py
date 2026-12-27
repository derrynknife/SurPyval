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


def seen_late():
    """60 units watched from 0, and 15 known only as they failed between 60
    and 65."""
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
    return x, Z, c, tl, tr


@pytest.mark.parametrize(
    "kind, estimates",
    [
        # (the shape was -0.292, -0.232, -0.279 and -0.294)
        ("PH", [-0.25204, 0.2856, 0.37543]),
        ("AFT", [-0.2219, 0.3089, 0.1881]),
        ("PO", [-0.2376, 0.2906, -0.4123]),
        ("AH", [-0.2587, 0.3496, 0.0]),
    ],
)
def test_fits_with_units_seen_to_fail_late(kind, estimates):
    """Nothing warned of the wrong ones. The likelihood is checked with 50
    digits (the odds of surviving are multiplied, in a proportional odds
    model), and its slopes there, but for the additive model's, whose
    coefficient is as low as it can be."""
    mpmath = pytest.importorskip("mpmath")
    x, Z, c, tl, tr = seen_late()
    with warnings.catch_warnings():
        # (the additive fit ends at its bound, "unverified")
        warnings.simplefilter("ignore" if kind == "AH" else "error")
        model = getattr(sp, kind)(sp.Gompertz).fit(
            x, Z=Z[:, None], c=c, tl=tl, tr=tr
        )
    assert model.params == pytest.approx(estimates, abs=2e-4)

    def neg_ll(shape, rate, coef):
        def H0(t):
            return rate / shape * mpmath.expm1(shape * t)

        def h0(t):
            return rate * mpmath.exp(shape * t)

        def H(t, z):
            phi = mpmath.exp(-coef * z if kind == "PO" else coef * z)
            if kind == "PH":
                return phi * H0(t)
            if kind == "AFT":
                return H0(phi * t)
            if kind == "AH":
                return H0(t) + coef * z * t
            return mpmath.log1p(phi * mpmath.expm1(H0(t)))

        def h(t, z):
            phi = mpmath.exp(-coef * z if kind == "PO" else coef * z)
            if kind == "PH":
                return phi * h0(t)
            if kind == "AFT":
                return phi * h0(phi * t)
            if kind == "AH":
                return h0(t) + coef * z
            rise = phi * mpmath.exp(H0(t)) * h0(t)
            return rise / (1 + phi * mpmath.expm1(H0(t)))

        total = mpmath.mpf(0)
        for i in range(len(x)):
            z, at, since = (mpmath.mpf(float(v[i])) for v in (Z, x, tl))
            total += H(at, z) - H(since, z)
            if c[i] == 0:
                total -= mpmath.log(h(at, z))
            if np.isfinite(tr[i]):
                rise = H(mpmath.mpf(tr[i]), z) - H(since, z)
                total += mpmath.log(-mpmath.expm1(-rise))
        return total

    with mpmath.workdps(50):
        at = [mpmath.mpf(float(v)) for v in model.params]
        # (a window that holds a little over 1e-7 of its start's is still the
        # difference of its ends, with half of their digits)
        assert model.neg_ll() == pytest.approx(float(neg_ll(*at)), abs=1e-7)
        if kind == "AH":
            return
        step = mpmath.mpf(10) ** -15
        for i in range(3):
            up = [v + (step if i == j else 0) for j, v in enumerate(at)]
            down = [v - (step if i == j else 0) for j, v in enumerate(at)]
            slope = (neg_ll(*up) - neg_ll(*down)) / (2 * step)
            assert abs(float(slope)) < 1e-2


def test_a_rate_with_few_digits_is_not_halved_without_end():
    """It took all memory in an additive hazards fit, where the two parts of
    the hazard cancelled: each half of a piece differed from it by noise."""
    from surpyval.univariate.parametric._rate_across import where_it_changes

    asked = []

    def rate(t, rows):
        asked.append(t.size)
        if sum(asked) > 1e6:
            raise MemoryError("the window is halved without end")
        return np.exp(-0.03 * t) * (1 + 1e-5 * np.sin(1e9 * t))

    ends = np.array([1.0]), np.array([60.0])
    found = where_it_changes(
        np.array([1.0]), *ends, np.array([0]), rate, by_log=True
    )
    right = (np.exp(-0.03) - np.exp(-1.8)) / 0.03
    assert found == pytest.approx(right, rel=1e-4)
