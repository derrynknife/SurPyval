"""The method of moments: fixed parameters, the search, starts that are
never NaN, and the numeric path with an offset.
"""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as surv
from surpyval import Weibull


def test_mom_never_returns_a_nan_objective_start():
    np.random.seed(0)
    x = surv.BetaGeometric.random(500, 5.0, 3.0)
    # the default start a = 1 has no finite mean
    with pytest.raises(ValueError, match="moments are not finite"):
        surv.BetaGeometric.fit(x, how="MOM", fixed={"b": 3.0})
    # a valid start works
    model = surv.BetaGeometric.fit(x, how="MOM", fixed={"b": 3.0}, init=[4.0])
    assert model.moment(1) == pytest.approx(x.mean(), rel=1e-4)


def test_mom_with_fixed_matches_only_the_free_moments():
    np.random.seed(1)
    x = surv.Weibull.random(50, 10, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.Weibull.fit(x, how="MOM", fixed={"beta": 2})
    assert model.params[1] == 2
    # one free parameter, one equation: the mean is matched exactly
    assert model.mean() == pytest.approx(x.mean(), rel=1e-4)


def test_mom_search_backs_away_from_missing_moments():
    # With alpha fixed well below the data's scale, matching the mean
    # needs a LogLogistic shape just above 1, next to the region where the
    # mean does not exist. The search used to step in, end on a nan
    # objective and report it; that region now reads as +inf.
    np.random.seed(0)
    x = surv.LogLogistic.random(100, 10, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.LogLogistic.fit(x, how="MOM", fixed={"alpha": 2.0})
    assert 1 < model.params[1] < 1.5
    assert model.mean() == pytest.approx(x.mean(), rel=1e-4)


def test_mom_with_every_parameter_fixed():
    model = surv.Weibull.fit(
        [1.0, 2.0, 3.0], how="MOM", fixed={"alpha": 3.0, "beta": 2.0}
    )
    np.testing.assert_allclose(model.params, [3.0, 2.0])


# ---------------------------------------------------------------------------
# #275: the numeric MOM path optimises to convergence.
# ---------------------------------------------------------------------------


class TestMOMNumericPath:
    def test_mom_offset_recovers_parameters(self):
        # 275: tol=1e-1 used to stop the optimiser at beta ~ 3-4.
        np.random.seed(12)
        T = 50 + 10 * np.random.weibull(2, 5000)
        m = Weibull.fit(x=T, how="MOM", offset=True)
        assert m.gamma == pytest.approx(50.0, abs=1.0)
        assert m.params[0] == pytest.approx(10.0, rel=0.1)
        assert m.params[1] == pytest.approx(2.0, rel=0.1)


# ---------------------------------------------------------------------------
# Ordinary samples are started from where the moments exist.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e4])
def test_gamma_moments_are_the_closed_form(scale):
    """``shape = mean^2 / var`` and ``rate = mean / var``, in exact
    arithmetic. The shape here, 191, is past where the Gamma function
    overflows, and the fit "could not start"."""
    values = ["9", "10", "11", "10.5", "9.4"]
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / 5
    var = sum((v - mean) ** 2 for v in exact) / 5
    x = scale * np.array([float(v) for v in values])
    model = surv.Gamma.fit(x, how="MOM")
    np.testing.assert_allclose(
        model.params,
        [float(mean**2 / var), float(mean / var) / scale],
        rtol=1e-12,
    )
    assert model.mean() == pytest.approx(x.mean(), rel=1e-12)
    assert model.var() == pytest.approx(x.var(), rel=1e-9)


@pytest.mark.parametrize("shape", [0.4, 3.0, 169.5, 171.0, 5000.0])
def test_gamma_moment_at_any_shape(shape):
    """``E[X^m] = shape (shape + 1) ... (shape + m - 1) / rate^m``; the
    ratio of Gamma functions was nan from a shape of 172 on."""
    for m in (1, 2, 3, 4):
        exact = Fraction(1)
        for i in range(m):
            exact *= (Fraction(shape) + i) / 2
        got = surv.Gamma.moment(m, shape, 2.0)
        assert got == pytest.approx(float(exact), rel=1e-12)


def test_gamma_moments_with_a_large_shape_and_an_offset():
    """Little skewness needs a large shape, ``4 / skewness^2``. The search
    was stopped at a shape of 168.6, where the moments turned nan."""
    x = np.array([20.0, 21.0, 22.0, 23.0, 24.3])
    skewness = np.mean((x - x.mean()) ** 3) / x.std() ** 3
    assert 4 / skewness**2 > 172
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.Gamma.fit(x, how="MOM", offset=True)
    assert model.params[0] == pytest.approx(4 / skewness**2, rel=1e-2)


def test_loglogistic_moments_from_two_values():
    """The probability plot's shape, the usual start, is below 2, where
    the variance is infinite. The coefficient of variation gives the shape
    by ``tan(b) / b = 1 + cv^2`` with ``b = pi / shape``, checked here on
    the answer, with the moments from their integrals."""
    x = np.array([2.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha, beta = surv.LogLogistic.fit(x, how="MOM").params
    b = np.pi / beta
    assert np.tan(b) / b == pytest.approx(np.mean(x**2) / 3.5**2, rel=1e-6)
    for m in (1, 2):
        moment, _ = quad(
            lambda u: (alpha * (u / (1 - u)) ** (1 / beta)) ** m, 0, 1
        )
        assert moment == pytest.approx(np.mean(x**m), rel=1e-6)


def test_loglogistic_moments_on_every_small_sample():
    """A sample of two or more distinct values always has its answer."""
    values = [0.01, 1.0, 2.0, 50.0]
    for n in (2, 3, 4):
        for x in itertools.combinations_with_replacement(values, n):
            if len(set(x)) < 2:
                continue
            x = np.array(x)
            model = surv.LogLogistic.fit(x, how="MOM")
            b = np.pi / model.params[1]
            np.testing.assert_allclose(
                np.tan(b) / b - 1, x.var() / x.mean() ** 2, rtol=2e-4
            )
            assert model.mean() == pytest.approx(x.mean(), rel=1e-3)


def test_loglogistic_moments_with_an_offset():
    x = 20 + surv.LogLogistic.qf(np.linspace(0.02, 0.98, 40), 10, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.LogLogistic.fit(x, how="MOM", offset=True)
    assert model.params[1] > 3 and model.gamma < x.min()
    assert model.mean() == pytest.approx(x.mean(), rel=1e-5)


def test_loglogistic_fixed_where_no_mean_exists_is_refused():
    with pytest.raises(ValueError, match="moments are not finite"):
        surv.LogLogistic.fit([2, 5], how="MOM", fixed={"beta": 0.9})


# ---------------------------------------------------------------------------
# Moments that are not matched are said.
# ---------------------------------------------------------------------------


def test_moments_not_matched_are_named():
    """The closest ExpoWeibull has a mean of 6.545 where the sample's is
    6.375: 0.013 standard deviations, and nothing was said."""
    x = np.array([1.0, 1, 1, 2, 2, 3, 40, 1])
    message = (
        r"did not match the sample moments: the closest ExpoWeibull found "
        r"has mean 6\.5\d+ \(the sample's is 6\.375\), standard deviation "
        r".*, skewness .*how='MLE'"
    )
    with pytest.warns(UserWarning, match=message) as caught:
        model = surv.ExpoWeibull.fit(x, how="MOM")
    assert len(caught) == 1
    # The mean it names is the model's, from its survival function
    mean, _ = quad(model.sf, 0, np.inf, limit=500, epsabs=1e-6)
    assert mean == pytest.approx(6.545, abs=1e-3)


def test_moments_out_of_reach_name_only_those():
    """An offset Exponential's offset is ``mean - sd``, here past the first
    failure: the mean can be matched, and the standard deviation cannot."""
    x = [10.0, 14.0, 15.0, 15.5, 16.0]
    assert np.mean(x) - np.std(x) > 10
    with pytest.warns(UserWarning, match="standard deviation .* sample's"):
        surv.Exponential.fit(x, how="MOM", offset=True)


@pytest.mark.parametrize(
    "dist", ["Weibull", "Gamma", "LogLogistic", "Normal", "InverseGaussian"]
)
def test_two_moments_are_matched_in_silence(dist):
    x = np.array([3.1, 4.7, 5.2, 6.6, 8.3, 9.9, 12.4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(surv, dist).fit(x, how="MOM")
    assert model.mean() == pytest.approx(x.mean(), rel=1e-4)
    assert model.var() == pytest.approx(x.var(), rel=1e-3)
