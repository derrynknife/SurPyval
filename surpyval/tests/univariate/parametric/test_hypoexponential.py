"""The hypoexponential distribution: a sum of exponential stages."""

import itertools
import warnings
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from types import SimpleNamespace

import autograd.numpy as anp
import numpy as np
import pandas as pd
import pytest
from autograd import grad, hessian
from scipy import integrate, linalg, optimize, stats

import surpyval
from surpyval import (
    Exponential,
    Gamma,
    GeneralizedF,
    Hypoexponential,
    Parametric,
    SurpyvalData,
    Weibull,
)
from surpyval.tests._helpers import json_round_trip
from surpyval.univariate._lr_edge_start import EdgeStartSearch
from surpyval.univariate.parametric.distributions.hypoexponential import (
    Hypoexponential_,
    _slowest_first,
)
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter

RATES = (0.5, 1.5, 3.0)


FUNCTIONS = ("sf", "ff", "df", "hf", "log_sf", "log_ff", "log_df")


def _in_400_digits(x, rates):
    """The functions from the partial fractions in 400 digits, equal rates
    moved apart by parts in 1e60 (which changes them by less)."""
    with localcontext() as context:
        context.prec = 400
        context.Emin, context.Emax = -(10**15), 10**15
        x = Decimal(float(x))
        r = [
            Decimal(float(v)) * (1 + Decimal(i).scaleb(-60))
            for i, v in enumerate(rates)
        ]
        sf = df = Decimal(0)
        for i, own in enumerate(r):
            term = (-own * x).exp()
            for j, other in enumerate(r):
                if j != i:
                    term *= other / (other - own)
            sf += term
            df += own * term
        values = (sf, 1 - sf, df, df / sf, sf.ln(), (1 - sf).ln(), df.ln())
        return {k: float(v) for k, v in zip(FUNCTIONS, values)}


# -- closed forms -----------------------------------------------------------


def test_sf_starts_at_one_and_decreases_to_zero():
    x = np.linspace(0.0, 60.0, 601)
    sf = Hypoexponential.sf(x, *RATES)
    assert sf[0] == 1.0
    assert np.all(np.diff(sf) <= 0)
    assert sf[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.all((0.0 <= sf) & (sf <= 1.0))
    assert np.allclose(sf + Hypoexponential.ff(x, *RATES), 1.0)


def test_two_stage_matches_direct_convolution():
    a, b = 0.7, 2.3
    x = np.linspace(0.0, 10.0, 101)
    direct = (b * np.exp(-a * x) - a * np.exp(-b * x)) / (b - a)
    assert np.allclose(Hypoexponential.sf(x, a, b), direct, atol=1e-14)
    density = a * b / (b - a) * (np.exp(-a * x) - np.exp(-b * x))
    assert np.allclose(Hypoexponential.df(x, a, b), density, atol=1e-14)


def test_mean_and_variance_are_sums_of_stage_moments():
    rates = np.array(RATES)
    assert Hypoexponential.mean(*RATES) == pytest.approx(np.sum(1 / rates))
    model = Hypoexponential.from_params(RATES)
    assert model.mean() == pytest.approx(np.sum(1 / rates))
    assert model.var() == pytest.approx(np.sum(1 / rates**2))
    # moments against the integrated density, up to order 4
    for m in range(1, 5):
        expected = integrate.quad(
            lambda t: t**m * Hypoexponential.df(t, *RATES), 0, np.inf
        )[0]
        assert Hypoexponential.moment(m, *RATES) == pytest.approx(
            expected, rel=1e-8
        )


def test_density_integrates_to_one_and_matches_sf_slope():
    total = integrate.quad(lambda t: Hypoexponential.df(t, *RATES), 0, np.inf)
    assert total[0] == pytest.approx(1.0, abs=1e-10)
    x = np.linspace(0.1, 8.0, 50)
    h = 1e-6
    slope = (
        Hypoexponential.sf(x - h, *RATES) - Hypoexponential.sf(x + h, *RATES)
    ) / (2 * h)
    assert np.allclose(Hypoexponential.df(x, *RATES), slope, rtol=1e-6)


def test_hazard_identities():
    x = np.linspace(0.1, 8.0, 50)
    sf = Hypoexponential.sf(x, *RATES)
    assert np.allclose(Hypoexponential.Hf(x, *RATES), -np.log(sf))
    assert np.allclose(
        Hypoexponential.hf(x, *RATES), Hypoexponential.df(x, *RATES) / sf
    )
    # the hazard starts at zero (every stage must complete) and tends
    # to the slowest stage rate
    assert Hypoexponential.hf(0.0, *RATES) == pytest.approx(0.0)
    assert Hypoexponential.hf(200.0, *RATES) == pytest.approx(
        min(RATES), rel=1e-6
    )


def test_qf_inverts_ff():
    u = np.array([1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-6])
    q = Hypoexponential.qf(u, *RATES)
    assert np.all(np.diff(q) > 0)
    assert np.allclose(Hypoexponential.ff(q, *RATES), u, atol=1e-12)
    assert Hypoexponential.qf(0.0, *RATES) == 0.0
    assert Hypoexponential.qf(1.0, *RATES) == np.inf
    scalar = Hypoexponential.qf(0.5, *RATES)
    assert np.ndim(scalar) == 0
    with pytest.warns(UserWarning, match=r"outside \[0, 1\]"):
        assert np.isnan(Hypoexponential.qf(1.5, *RATES))


def test_single_rate_is_exponential():
    x = np.linspace(0.0, 10.0, 51)
    for fn in ("sf", "ff", "df", "hf", "Hf"):
        assert np.allclose(
            getattr(Hypoexponential, fn)(x, 2.0),
            getattr(Exponential, fn)(x, 2.0),
        )
    assert Hypoexponential.mean(2.0) == pytest.approx(0.5)
    u = np.array([0.1, 0.5, 0.9])
    assert np.allclose(Hypoexponential.qf(u, 2.0), Exponential.qf(u, 2.0))


def test_random_matches_sf(seed=3):
    np.random.seed(seed)
    draws = Hypoexponential.random(100_000, *RATES)
    assert draws.shape == (100_000,)
    assert np.all(draws > 0)
    for u in (0.1, 0.5, 0.9):
        q = Hypoexponential.qf(u, *RATES)
        assert np.mean(draws > q) == pytest.approx(1 - u, abs=0.006)
    assert draws.mean() == pytest.approx(
        Hypoexponential.mean(*RATES), rel=0.02
    )
    # tuple sizes broadcast per stage
    assert Hypoexponential.random((4, 5), *RATES).shape == (4, 5)


def test_model_random_goes_through_qf():
    model = Hypoexponential.from_params(RATES)
    np.random.seed(5)
    draws = model.random(50_000)
    assert draws.shape == (50_000,)
    q = Hypoexponential.qf(0.5, *RATES)
    assert np.mean(draws > q) == pytest.approx(0.5, abs=0.01)


# -- the model object --------------------------------------------------------


def test_from_params_builds_a_variable_arity_model():
    two = Hypoexponential.from_params([1.0, 2.0])
    five = Hypoexponential.from_params([1.0, 2.0, 3.0, 4.0, 5.0])
    assert isinstance(two, Parametric)
    assert (two.k, five.k) == (2, 5)
    assert five.dist.parameter_names == [
        "lambda_1",
        "lambda_2",
        "lambda_3",
        "lambda_4",
        "lambda_5",
    ]
    assert five.dist.name == "Hypoexponential"
    # a fresh instance per arity; the exported singleton is untouched
    assert Hypoexponential.k == 0
    assert isinstance(five.dist, Hypoexponential_)
    x = np.array([0.5, 1.0, 2.0])
    assert np.allclose(five.sf(x), Hypoexponential.sf(x, 1, 2, 3, 4, 5))
    assert "lambda_5" in repr(five)


def test_from_params_supports_offset_lfp_and_zi():
    shifted = Hypoexponential.from_params(RATES, gamma=2.0)
    assert shifted.sf(1.0) == 1.0
    assert shifted.sf(3.0) == pytest.approx(Hypoexponential.sf(1.0, *RATES))
    assert shifted.mean() == pytest.approx(Hypoexponential.mean(*RATES) + 2.0)
    cured = Hypoexponential.from_params(RATES, lfp_p=0.8)
    assert cured.sf(1e6) == pytest.approx(0.2)


def test_serialisation_round_trip():
    model = Hypoexponential.from_params(RATES)
    d = model.to_dict()
    assert d["distribution"] == "Hypoexponential"
    assert d["param_names"] == ["lambda_1", "lambda_2", "lambda_3"]
    restored = surpyval.from_dict(json_round_trip(d))
    assert isinstance(restored, Parametric)
    assert restored.k == 3
    assert restored.dist.parameter_names == model.dist.parameter_names
    x = np.linspace(0.0, 10.0, 21)
    assert np.array_equal(restored.sf(x), model.sf(x))
    assert np.array_equal(restored.ff(x), model.ff(x))
    assert restored.mean() == model.mean()
    # the class-level reader and JSON file paths agree too
    assert np.array_equal(
        Parametric.from_dict(json_round_trip(d)).sf(x), model.sf(x)
    )
    # a different arity round-trips to a different arity
    six = Hypoexponential.from_params([1, 2, 3, 4, 5, 6])
    assert surpyval.from_dict(json_round_trip(six.to_dict())).k == 6


def test_serialisation_round_trip_json_file(tmp_path):
    model = Hypoexponential.from_params(RATES, gamma=1.0)
    fp = tmp_path / "hypo.json"
    model.to_json(fp)
    restored = surpyval.from_json(fp)
    x = np.array([1.5, 3.0, 6.0])
    assert np.array_equal(restored.sf(x), model.sf(x))
    assert restored.gamma == 1.0


# -- validation ---------------------------------------------------------------


@pytest.mark.parametrize(
    "rates, match",
    [
        ([], "non-empty"),
        ([[1.0, 2.0]], "one-dimensional"),
        ([1.0, -2.0], "strictly positive"),
        ([1.0, 0.0], "strictly positive"),
        ([1.0, np.inf], "finite"),
        ([1.0, np.nan], "finite"),
    ],
)
def test_invalid_rates_are_refused(rates, match):
    with pytest.raises(ValueError, match=match):
        Hypoexponential.from_params(rates)
    with pytest.raises(ValueError, match=match):
        Hypoexponential.sf(1.0, *rates)


# -- equal and close rates ----------------------------------------------------

_FUNCTIONS = ("sf", "ff", "df", "hf", "Hf", "log_sf", "log_ff", "log_df")


@pytest.mark.parametrize("m, rate", [(2, 1.0), (3, 2.0), (5, 0.3)])
def test_equal_rates_are_the_erlang(m, rate):
    # from the origin, through the series and the matrix forms, to a tail
    # where sf and df underflow but their logs do not
    x = np.array([1e-12, 1e-3, 0.1, 0.5, 1.0, 3.0, 10.0, 50.0, 2000.0])
    x = x / rate
    rates = [rate] * m
    for fn in _FUNCTIONS:
        got = getattr(Hypoexponential, fn)(x, *rates)
        want = getattr(Gamma, fn)(x, m, rate)
        assert np.allclose(got, want, rtol=1e-12, atol=0), fn
    model = Hypoexponential.from_params(rates)
    assert model.k == m
    assert np.allclose(model.sf(x), Gamma.sf(x, m, rate), rtol=1e-12, atol=0)
    u = np.array([1e-9, 0.1, 0.5, 0.9, 1 - 1e-9])
    assert np.allclose(
        Hypoexponential.qf(u, *rates), Gamma.qf(u, m, rate), rtol=1e-10
    )


def _exact(x, rates):
    """sf, ff and df from the generator's matrix exponential in 150-digit
    arithmetic."""
    mp = pytest.importorskip("mpmath")
    m = len(rates)
    with mp.workdps(150):
        Q = mp.zeros(m + 1, m + 1)
        for i, r in enumerate(rates):
            Q[i, i] = -mp.mpf(float(r))
            Q[i, i + 1] = mp.mpf(float(r))
        row = mp.expm(Q * mp.mpf(float(x)), method="taylor")
        sf = mp.fsum(row[0, j] for j in range(m))
        return float(sf), float(row[0, m]), float(rates[-1] * row[0, m - 1])


@pytest.mark.parametrize(
    "rates",
    [
        # four rates 1e-5 apart (relative): the partial fractions gave
        # twice the density and a CDF 18% off at x = 2
        0.5 * (1 + 1e-5 * np.array([-1.5, -0.5, 0.5, 1.5])),
        np.array([1.0, 1.0 + 1e-9, 3.0]),
        np.array([0.2, 0.2, 0.2 * (1 + 1e-3), 5.0]),
    ],
)
def test_close_rates_keep_their_precision(rates):
    x = np.array([0.05, 0.5, 2.0, 8.0, 20.0, 60.0])
    for fn, values in zip(
        ("sf", "ff", "df"), zip(*[_exact(t, rates) for t in x])
    ):
        got = getattr(Hypoexponential, fn)(x, *rates)
        assert np.allclose(got, values, rtol=1e-12, atol=0), fn


def test_two_close_rates_match_the_two_stage_closed_form():
    # (b e^(-a x) - a e^(-b x)) / (b - a) in a form that does not cancel:
    # e^(-a x) (1 + a (1 - e^(-(b - a) x)) / (b - a))
    a, b = 1.0, 1.0 + 1e-4
    x = np.array([1.5, 3.0, 10.0, 30.0])
    d = b - a
    sf = np.exp(-a * x) * (1 + a * -np.expm1(-d * x) / d)
    assert np.allclose(Hypoexponential.sf(x, a, b), sf, rtol=1e-12)


def test_moments_with_equal_rates_are_the_erlang():
    for k in range(1, 5):
        erlang = np.prod(np.arange(3, 3 + k)) / 2.0**k
        assert Hypoexponential.moment(k, 2.0, 2.0, 2.0) == pytest.approx(
            erlang, rel=1e-14
        )
    model = Hypoexponential.from_params([2.0, 2.0, 2.0])
    assert model.var() == pytest.approx(3 / 4)


# -- derivatives --------------------------------------------------------------


def _central(f, at, eps=1e-6):
    at = np.asarray(at, dtype=float)
    steps = eps * np.eye(len(at))
    return np.array([(f(at + s) - f(at - s)) / (2 * eps) for s in steps])


@pytest.mark.parametrize("rates", [(0.5, 1.5, 3.0), (1.0, 1.0), (0.7,)])
@pytest.mark.parametrize("fn", _FUNCTIONS)
def test_derivatives_match_finite_differences(fn, rates):
    # The likelihood is differentiated in the rates (to second order, for
    # the Hessian) and, with an offset, in x
    x = np.array([0.05, 0.4, 1.3, 2.5, 7.0, 30.0])

    def total(r):
        return anp.sum(getattr(Hypoexponential, fn)(x, *r))

    rates = np.array(rates)
    gradient = grad(total)
    assert np.allclose(
        gradient(rates), _central(total, rates), rtol=1e-6, atol=1e-8
    )
    assert np.allclose(
        hessian(total)(rates),
        _central(gradient, rates),
        rtol=1e-5,
        atol=1e-7,
    )
    in_x = grad(lambda t: anp.sum(getattr(Hypoexponential, fn)(t, *rates)))
    eps = 1e-6
    by_x = (
        getattr(Hypoexponential, fn)(x + eps, *rates)
        - getattr(Hypoexponential, fn)(x - eps, *rates)
    ) / (2 * eps)
    assert np.allclose(in_x(x), by_x, rtol=1e-6, atol=1e-8)


# -- fitting ------------------------------------------------------------------


def _neg_ll(model, data):
    return float(
        model.dist._neg_ll_func(
            data, *model.params, model.gamma, model.f0, model.lfp_p
        )
    )


def test_fit_recovers_the_rates():
    x = Hypoexponential.random(3000, 0.5, 2.0, random_state=11)
    model = Hypoexponential.fit(x, stages=2)
    assert isinstance(model, Parametric)
    assert model.k == 2
    assert model.maximum == "verified"
    se = model.standard_errors()
    assert np.all(np.abs(model.params - [0.5, 2.0]) < 3 * se)
    assert model.params[0] < model.params[1]


def test_fit_with_censoring_and_truncation_is_a_maximum():
    x = Hypoexponential.random(400, 0.3, 1.2, random_state=4)
    keep = x > 0.5
    x = x[keep]
    c = (x > 8).astype(int)
    x = np.minimum(x, 8)
    model = Hypoexponential.fit(x, c, tl=0.5, stages=2)
    assert model.maximum == "not proven"
    data = SurpyvalData(x, c, tl=0.5)
    best = _neg_ll(model, data)
    for step in ([1, 0], [0, 1], [1, 1], [1, -1]):
        for sign in (1, -1):
            moved = Hypoexponential.from_params(
                model.params * (1 + sign * 1e-3 * np.array(step))
            )
            assert _neg_ll(moved, data) > best


def test_erlang_data_give_equal_rates():
    x = Gamma.random(200, 3, 1.0, random_state=2)
    model = Hypoexponential.fit(x, stages=3)
    assert model.maximum == "not proven"
    rates = model.params
    assert np.all(np.diff(rates) >= 0)
    assert np.ptp(rates) < 1e-2 * rates.mean()
    # an Erlang of three stages is a Hypoexponential of three: the fit is
    # at least as likely as the best of them
    erlang = Gamma.fit(x, fixed={"alpha": 3})
    assert model.log_likelihood >= erlang.log_likelihood - 1e-6


def test_one_stage_is_the_exponential():
    x = Weibull.random(50, 10, 1.3, random_state=5)
    c = (x > 15).astype(int)
    one = Hypoexponential.fit(np.minimum(x, 15), c, stages=1)
    exponential = Exponential.fit(np.minimum(x, 15), c)
    assert one.params == pytest.approx(exponential.params, rel=1e-6)


def test_stages_is_required_and_checked():
    x = [1.0, 2.0, 3.0, 4.5]
    with pytest.raises(ValueError, match="stages"):
        Hypoexponential.fit(x)
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="stages"):
            Hypoexponential.fit(x, stages=bad)


def test_a_fitted_model_refits_with_its_own_stages():
    x = Hypoexponential.random(300, 0.4, 1.0, 3.0, random_state=8)
    model = Hypoexponential.fit(x, stages=3)
    again = model.dist.fit(x)
    assert again.k == 3
    assert np.allclose(again.params, model.params)
    assert model.dist.fit(x, stages=2).k == 2


def test_fit_paths_agree():
    x = Hypoexponential.random(200, 0.5, 2.0, random_state=3)
    c = (x > 4).astype(int)
    x = np.minimum(x, 4)
    model = Hypoexponential.fit(x, c, stages=2)
    df = pd.DataFrame({"t": x, "status": c})
    by_df = Hypoexponential.fit_from_df(
        df, x_col="t", c_col="status", stages=2
    )
    by_data = Hypoexponential.fit(SurpyvalData(x, c), stages=2)
    for other in (by_df, by_data):
        assert np.allclose(other.params, model.params, rtol=1e-8)


def test_too_many_stages_warn_and_point_to_fewer():
    # more spread than one exponential stage (a coefficient of variation
    # above 1): no sum of stages fits better than the fewest
    x = Weibull.random(100, 10, 0.8, random_state=3)
    c = np.where(np.arange(100) % 4 == 0, -1, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Hypoexponential.fit(x, c, stages=2)
    assert model.maximum == "no finite maximum"
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1
    assert "stages=1" in messages[0]


def test_failures_at_known_ages_have_a_best_second_stage():
    """The same lives, all seen to fail: a second stage that takes next to no
    time is a little better than none (each failure gains by the first rate
    over the second), and there is a best one. The search stopped short of it,
    at a rate of 2,308, and said that there was none."""
    x = Weibull.random(100, 10, 0.8, random_state=3)
    model = Hypoexponential.fit(x, stages=2)
    assert model.maximum_exists and model.maximum == "not proven"
    a, b = model.params

    def log_likelihood(a, b):
        return np.sum(
            np.log(a)
            - np.log1p(-a / b)
            - a * x
            + np.log(-np.expm1((a - b) * x))
        )

    one_stage = np.sum(np.log(1 / x.mean()) - x / x.mean())
    top = log_likelihood(a, b)
    # (in 40 digits, 0.0031709 above, with the first rate that has the mean)
    assert top - one_stage == pytest.approx(0.003171, abs=2e-6)
    for up in (0.8, 0.9, 1.1, 1.25):
        assert log_likelihood(1 / (x.mean() - 1 / (up * b)), up * b) < top


def test_offset_and_limited_failure_fits():
    x = 5 + Hypoexponential.random(400, 0.5, 2.0, random_state=9)
    shifted = Hypoexponential.fit(x, stages=2, offset=True)
    assert shifted.gamma < x.min()
    assert shifted.gamma == pytest.approx(5, abs=0.3)
    lives = Hypoexponential.random(400, 0.5, 2.0, random_state=10)
    lives[:100] = np.inf
    c = (lives > 15).astype(int)
    cured = Hypoexponential.fit(np.minimum(lives, 15), c, stages=2, lfp=True)
    assert cured.lfp_p == pytest.approx(0.75, abs=0.06)


def test_a_fitted_model_has_bounds_and_round_trips():
    x = Hypoexponential.random(300, 0.5, 2.0, random_state=12)
    model = Hypoexponential.fit(x, stages=2)
    t = np.array([0.5, 2.0, 6.0])
    bounds = model.cb(t, alpha_ci=0.1)
    assert np.all(bounds[:, 0] <= model.sf(t))
    assert np.all(model.sf(t) <= bounds[:, 1])
    restored = surpyval.from_dict(json_round_trip(model.to_dict()))
    assert restored.k == 2
    assert np.array_equal(restored.sf(t), model.sf(t))
    assert np.allclose(restored.cb(t, alpha_ci=0.1), bounds)


def test_rates_are_put_slowest_first_with_their_covariance():
    cov = np.array([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
    model = SimpleNamespace(
        params=np.array([2.0, 1.0]),
        _covariance=cov,
        hess_inv=cov[:2, :2],
        dist=Hypoexponential_("Hypoexponential", 2),
    )
    _slowest_first(model)
    assert np.array_equal(model.params, [1.0, 2.0])
    assert np.array_equal(
        model._covariance,
        [[2.0, 0.1, 0.3], [0.1, 1.0, 0.2], [0.3, 0.2, 3.0]],
    )
    assert np.array_equal(model.hess_inv, [[2.0, 0.1], [0.1, 1.0]])
    assert (model.lambda_1, model.lambda_2) == (1.0, 2.0)


def test_fit_bayes_refuses_and_says_what_to_use():
    with pytest.raises(ValueError, match="stages"):
        Hypoexponential.fit_bayes([1.0, 2.0, 3.0])


def test_from_params_rejects_offset_on_top_of_invalid_rates_first():
    with pytest.raises(ValueError, match="strictly positive"):
        Hypoexponential.from_params([-1.0], gamma=1.0)


# -- the likelihood where a rate has rounded to 0 or infinity (#1993) --------
_CENSORED = SurpyvalData([1.0, 2.0, 4.0], c=[1, 1, 1], n=[1, 2, 1])
_FAILED = {
    "observed": SurpyvalData([1.0, 2.0, 4.0], c=[0, 1, 1]),
    "left": SurpyvalData([1.0, 2.0, 4.0], c=[-1, 1, 1]),
    "interval": SurpyvalData([[1.0, 2.0], [4.0, 4.0]], c=[2, 1]),
}


def _likelihood_at(data, *rates, gamma=0.0, f0=0.0, p=1.0):
    return Hypoexponential._neg_ll_func(data, *rates, gamma, f0, p)


def test_issue_1993_a_stage_of_rate_0_never_ends():
    # No unit fails: the likelihood of data with a failure is 0, and of
    # units that all outlived the test, 1; its limit from small rates.
    for rates in ([0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, np.inf]):
        for data in _FAILED.values():
            assert _likelihood_at(data, *rates) == np.inf
        assert _likelihood_at(_CENSORED, *rates) == pytest.approx(0, abs=1e-90)
    # With a share at 0, the units that did not fail there never do
    zeros = SurpyvalData([0.0, 1.0, 2.0], c=[0, 1, 1])
    limit = _likelihood_at(zeros, 0.0, 1.0, f0=0.3)
    assert limit == pytest.approx(-np.log(0.3) - 2 * np.log(0.7), rel=1e-14)


def test_issue_1993_a_rate_of_0_under_right_truncation():
    # A failure and a failure before the truncation time grow equally
    # rare: f(x) / F(tr) has a limit. With one other stage of rate 1,
    # f ~ lambda (1 - e^-x) and F ~ lambda (tr - 1 + e^-tr).
    x, tr = np.array([2.0, 3.0]), np.array([5.0, 6.0])
    F = tr - 1 + np.exp(-tr)
    exact = -np.sum(np.log(-np.expm1(-x) / F))
    for rates in ([0.0, 1.0], [1.0, 0.0]):
        got = _likelihood_at(SurpyvalData(x, tr=tr), *rates)
        assert got == pytest.approx(exact, rel=1e-12)
    # One stage alone is uniform before the truncation time
    got = _likelihood_at(SurpyvalData(x, tr=tr), 0.0)
    assert got == pytest.approx(np.log(30.0), rel=1e-12)


def test_issue_1993_a_stage_of_infinite_rate_takes_no_time():
    for data in (*_FAILED.values(), _CENSORED):
        for rates in ([np.inf, 0.4], [0.4, np.inf]):
            got = _likelihood_at(data, *rates)
            assert got == _likelihood_at(data, 0.4)
            near = [1e200 if r == np.inf else r for r in rates]
            assert got == pytest.approx(_likelihood_at(data, *near), rel=1e-12)
        assert _likelihood_at(data, np.inf, np.inf) == np.inf
        assert np.isnan(_likelihood_at(data, np.nan, 1.0))
    # Every unit fails at once: certain for a left-censored row, and with
    # a limited failure proportion a unit outlives any time with 1 - p
    left = SurpyvalData([2.0, 3.0], c=[-1, -1])
    assert _likelihood_at(left, np.inf, np.inf) == 0.0
    right = SurpyvalData([1.0, 3.0], c=[1, 1])
    got = _likelihood_at(right, np.inf, np.inf, p=0.6)
    assert got == pytest.approx(-2 * np.log(0.4), rel=1e-14)


def test_issue_1993_the_model_still_refuses_such_a_rate():
    for rates in ([0.0, 1.0], [np.inf, 1.0]):
        with pytest.raises(ValueError, match="strictly positive"):
            Hypoexponential.from_params(rates)
        with pytest.raises(ValueError, match="strictly positive"):
            Hypoexponential.sf(1.0, *rates)
    with pytest.raises(ValueError, match="strictly positive"):
        _likelihood_at(_CENSORED, -1.0, 1.0)


def _three_stages():
    r = np.random.default_rng(1)
    x = r.exponential([1, 2, 5], (60, 3)).sum(1)
    end = r.uniform(3, 20, 60)
    x, c = np.minimum(x, end).round(2), (x > end).astype(int)
    return Hypoexponential.fit(x, c, stages=3), x, c


def test_issue_1993_a_likelihood_ratio_search_passes_a_rate_of_0():
    # The search for lambda_1's bounds goes to rates that have rounded to 0
    # and infinity, and raised. The lower bound is where the likelihood,
    # refitted with lambda_1 held there, has fallen by the chi-squared
    # quantile; here by the matrix exponential of the stages' generator.
    model, x, c = _three_stages()
    lower, upper = model.param_cb("lambda_1", method="lr")

    def neg_ll(rates):
        T = np.diag(-rates) + np.diag(rates[:-1], 1)
        # (the stages renumbered: of a triangular matrix scipy divides by the
        # difference of two rates, and two are 1.5e-15 apart at the best)
        at = np.array([1, 0, 2])
        T = T[np.ix_(at, at)]
        P = linalg.expm(T * x[:, None, None])[:, 1, at]
        return -np.sum(
            np.log(np.where(c == 1, P.sum(1), P[:, -1] * rates[-1]))
        )

    best = neg_ll(np.asarray(model.params))
    assert best == pytest.approx(model.neg_ll(), rel=1e-10)

    def dropped(held):
        return 2 * (
            optimize.minimize(
                lambda u: neg_ll(np.r_[held, np.exp(u)]),
                np.log([1.0, 0.3]),
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-9},
            ).fun
            - best
        )

    assert dropped(lower) == pytest.approx(stats.chi2.ppf(0.95, 1), rel=1e-3)
    # (a stage that takes no time is well inside the region)
    assert upper == np.inf
    assert dropped(1e4) < 2.0


def test_issue_1993_what_a_search_asks_for_at_such_rates():
    # Each function a likelihood-ratio search evaluates gives its limit
    # where a rate has rounded to 0 or infinity, by the search's own road
    # (it does not go through ``_neg_ll_func``).
    model, _, _ = _three_stages()
    problem = model._lr_searches()._lr_problem()
    lean = problem.lean_data()
    assert lean is not None
    assert problem.lean_neg_ll(lean, np.array([0.0, 1.0, 1.0])) == np.inf
    fewer = Hypoexponential._neg_ll_func(model.surv_data, 1.0, 0.3, 0, 0, 1)
    at = np.array([np.inf, 1.0, 0.3])
    assert problem.lean_neg_ll(lean, at) == fewer
    np.testing.assert_array_equal(problem.lean_ll_gradient(at), 0.0)
    two = Hypoexponential.from_params([1.0, 0.3])
    t = np.array([2.0, 5.0])
    np.testing.assert_allclose(problem.function("sf")(t, *at), two.sf(t))
    (mean,) = model._lr_plain_fns("mean", [None])
    (median,) = model._lr_plain_fns("qf", [0.5])
    (window,) = model._cs_plain_fns([2.0], [1.0])
    assert mean(at) == pytest.approx(two.mean())
    assert median(at) == pytest.approx(two.qf(0.5))
    assert window(at) == pytest.approx(two.Hf(3.0) - two.Hf(1.0))
    never = np.array([0.0, 1.0, 0.3])
    np.testing.assert_allclose(problem.function("sf")(t, *never), 1.0)
    assert mean(never) > 1e100


def _zero_inflated():
    _, x, c = _three_stages()
    return Hypoexponential.fit(
        np.r_[0.0, 0.0, x], np.r_[0, 0, c], stages=3, zi=True
    )


def test_issue_1993_a_function_with_equal_rates_warns_beyond_the_plain_model():
    # The search of a plain model parts two equal rates; that of a model
    # with an offset, a limited failure population or zero inflation does
    # not, and its bounds on a function say so, not those on a rate.
    says = Hypoexponential._lr_function_can_be_short
    assert "equal rates" in says([0.355, 0.355, 0.355])
    assert "equal rates" in says([0.24, 2.4, 0.24001])
    assert says([0.2, 0.5, 1.4]) is None
    assert says([0.2, 0.2]) is None
    assert "no time" in says([0.2, 0.2, 1e6])
    assert "no time" in says([5e5, 0.2])

    out = np.array([[0.6, 0.8]])

    def said(model, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model._warn_may_be_short(out, "on sf", 0.01, "two-sided", **kwargs)
        return [str(w.message) for w in caught]

    model = _zero_inflated()
    assert says(model.params) is not None
    (text,) = said(model)
    assert "can be short of the region's extreme" in text
    assert "equal rates" in text
    assert said(model, function=False) == []
    plain, _, _ = _three_stages()
    assert says(plain.params) is not None
    assert said(plain) == []


def test_issue_1993_the_warning_reaches_the_user_with_bound_check(
    monkeypatch,
):
    # (the search's own answer given: it takes a minute)
    model = _zero_inflated()
    monkeypatch.setattr(
        type(model._lr_extended()),
        "_summary_cb_lr",
        lambda self, fns, *args, **kwargs: np.array([[7.1808, 11.5638]]),
    )
    with pytest.warns(RuntimeWarning, match="equal rates") as caught:
        model.mean_cb(method="lr")
    assert len(caught) == 1
    assert "bound_check(on='mean', alpha_ci=0.05)" in str(caught[0].message)
    assert caught[0].filename == __file__


def test_issue_1993_a_bound_search_parts_equal_rates(monkeypatch):
    # A fit with three equal rates, where a 99% lower bound on sf(5) was
    # 0.61429 with nothing said: the search stayed where all three are
    # equal. The region reaches 0.60864, at rates 0.2893, 0.2893 and 3.076.
    r = np.random.default_rng(3)
    x = r.exponential([1, 2, 5], (60, 3)).sum(1)
    end = r.uniform(3, 20, 60)
    x, c = np.minimum(x, end).round(2), (x > end).astype(int)
    model = Hypoexponential.fit(x, c, stages=3)
    assert np.ptp(model.params) < 1e-4

    def sf(theta):
        return float(Hypoexponential.sf(5.0, *theta))

    region = model._lr_searches()
    crit = stats.chi2.ppf(0.99, 1)
    search = region._psi_search_class(
        region, sf, [0, 1, 2], crit, (0.0, 1.0), [(None, None)] * 3
    )
    # (the shared search's answer given, for the time it takes)
    monkeypatch.setattr(
        EdgeStartSearch, "solve_side", lambda self, side: 0.61429
    )
    lower = search.solve_side(-1.0)
    assert lower == pytest.approx(0.60864, abs=1e-5)
    at = np.exp(search.settled_at)
    assert sf(at) == pytest.approx(lower, rel=1e-9)
    dropped = 2 * (region._lr_raw_neg_ll(at) - model.neg_ll())
    assert dropped == pytest.approx(crit, abs=1e-5)
    # An answer the region does not reach past is kept
    monkeypatch.setattr(EdgeStartSearch, "solve_side", lambda self, side: 0.6)
    assert search.solve_side(-1.0) == 0.6


def test_issue_1993_which_rates_a_bound_search_parts():
    splits = Hypoexponential._lr_splits
    assert splits(np.array([0.3, 0.3])) == []
    assert splits(np.array([0.2, 0.5, 1.4])) == []
    parted = splits(np.array([0.3, 2.0, 0.3]))
    assert len(parted) == 2
    for rates in parted:
        assert rates[1] == 2.0
        assert rates[0] < 0.3 < rates[2]
        assert rates[0] * rates[2] == pytest.approx(0.09)
    assert len(splits(np.array([0.3, 0.3, 0.3]))) == 4
    # A stage that takes no time is brought back, one at a time
    back = splits(np.array([np.inf, 0.2]))
    np.testing.assert_allclose(back, [[2.0, 0.2], [20.0, 0.2]])
    back = splits(np.array([1e200, 0.2, 1e300]))
    np.testing.assert_allclose(back, [[2.0, 0.2, 1e300], [20.0, 0.2, 1e300]])


def test_issue_1993_a_bound_search_brings_a_stage_back(monkeypatch):
    # A fit with a stage run off to a rate of 5e5: the search for the 95%
    # upper bound on the mean stopped where that stage takes no time, at
    # 10.98927, with nothing said. The region reaches 11.0222 (by a grid
    # over the shares and a polish), at rates 0.1032, 0.795 and 12.70.
    r = np.random.default_rng(29)
    x = r.exponential([1, 2, 5], (60, 3)).sum(1)
    end = r.uniform(3, 20, 60)
    x, c = np.minimum(x, end).round(2), (x > end).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # (no maximum)
        model = Hypoexponential.fit(x, c, stages=3)
    assert np.max(model.params) > 1e5
    region = model._lr_searches()
    crit = stats.chi2.ppf(0.95, 1)
    (mean,) = model._lr_plain_fns("mean", [None])
    search = region._psi_search_class(
        region, mean, [0, 1, 2], crit, (0.0, np.inf), [(None, None)] * 3
    )
    # (the shared search's answer given, for the time it takes)
    monkeypatch.setattr(
        EdgeStartSearch, "solve_side", lambda self, side: 10.98927
    )
    upper = search.solve_side(1.0)
    assert upper == pytest.approx(11.0222, abs=1e-4)
    rates = np.sort(np.exp(search.settled_at))
    assert rates == pytest.approx([0.1032, 0.795, 12.70], rel=2e-3)
    dropped = 2 * (region._lr_raw_neg_ll(rates) - model.neg_ll())
    assert dropped == pytest.approx(crit, abs=1e-5)


def test_issue_1993_the_search_leaves_out_a_stage_that_takes_no_time():
    # Rates (inf, r, r): the functions are those of the other stages, not
    # those at a very large rate, which equal rates once gave wrongly
    model, _, _ = _three_stages()
    problem = model._lr_searches()._lr_problem()
    x = np.array([0.5, 8.0, 40.0])
    names = ("sf", "ff", "df", "hf", "Hf")
    (mean,) = model._lr_plain_fns("mean", [None])
    (median,) = model._lr_plain_fns("qf", [0.5])
    inf, r = np.inf, 0.19
    for at in ([inf, r, r], [r, inf, r], [r, r, inf], [inf, inf, r]):
        fewer = [rate for rate in at if rate < inf]
        for name in names:
            np.testing.assert_array_equal(
                problem.function(name)(x, *at),
                getattr(Hypoexponential, name)(x, *fewer),
            )
        assert mean(np.array(at)) == Hypoexponential.mean(*fewer)
        assert median(np.array(at)) == Hypoexponential.qf(0.5, *fewer)
    # sf(8) of two stages of rate r, (1 + 8 r) e^(-8 r)
    got = problem.function("sf")(np.array([8.0]), inf, r, r)
    assert got == pytest.approx((1 + 8 * r) * np.exp(-8 * r), rel=1e-12)
    # No stage takes any time
    assert np.all(problem.function("sf")(x, inf, inf, inf) == 0)
    assert mean(np.array([inf, inf, inf])) < 1e-300


def test_issue_1993_an_open_end_is_infinite_or_0():
    # A search stops at the least rate a double holds, 2.2e-308, where the
    # mean and the quantiles are finite in a double and hf is not 0: the
    # region is open there, and the bound was given as 4.49e307 and 2.2e-308
    model, _, _ = _three_stages()
    (mean,) = model._lr_plain_fns("mean", [None])
    (last,) = model._lr_plain_fns("qf", [0.99])
    least = np.array([np.finfo(float).tiny, 1.0, 1.0])
    ends = np.array([[4.48, mean(least)], [5.0, last(least)]])
    np.testing.assert_array_equal(
        model._ends_at_an_edge(ends, "two-sided"),
        [[4.48, np.inf], [5.0, np.inf]],
    )
    hf = model._lr_searches()._lr_problem().function("hf")
    low = hf(np.array([5.0]), *least)
    np.testing.assert_array_equal(model._ends_at_an_edge(low, "lower"), [0.0])
    # (never an end moved into the region)
    np.testing.assert_array_equal(model._ends_at_an_edge(low, "upper"), low)
    np.testing.assert_array_equal(
        model._ends_at_an_edge([mean(least)], "lower"), [mean(least)]
    )
    # A family that is not read off its edges keeps its bounds
    other = Weibull.fit([1.0, 2.0, 3.0, 5.0])
    np.testing.assert_array_equal(
        other._ends_at_an_edge([1e301], "upper"), [1e301]
    )


def test_issue_1993_no_other_family_takes_the_search_off_its_edges():
    # (GeneralizedF has an ``_at_an_edge`` of its own, on P alone)
    problem = (
        GeneralizedF.fit(Weibull.random(40, 10, 2, random_state=1))
        ._lr_searches()
        ._lr_problem()
    )
    theta = np.array(problem.model.params)
    got = problem.lean_neg_ll(problem.lean_data(), theta)
    assert got == pytest.approx(problem.model.neg_ll(), rel=1e-9)
    assert not hasattr(GeneralizedF, "_lr_at_an_edge")
    assert not hasattr(GeneralizedF, "_lr_off_the_edge")


# -- a stage much faster than the others (#2160) -----------------------------


@pytest.mark.parametrize(
    "x, rates",
    [
        (8.6445, (5.6e14, 0.1865, 0.1866)),
        (8.0, (1e14, 0.19, 0.19)),
        (8.0, (5.574e14, 0.186495, 0.190260)),
        (8.0, (1e200, 0.19, 0.19)),
        # next to the largest double, where a power of 2 once overflowed
        (8.0, (1e307, 0.19, 0.19)),
        (8.0, (1.7e308, 0.19, 0.5)),
        (8.0, (1e16, 1e14, 0.19)),
        # the sizes of the coefficients sum to just below and just above 100,
        # where the partial fractions give way to the matrix exponential
        (3.0, (1e14, 1.0, 1.0204)),
        (3.0, (1e14, 1.0, 1.0200)),
        # a time long for the fast stage and short for the slow ones, where
        # the partial fractions of F and f cancel
        (1e-6, (1e12, 1.0, 2.0)),
        (1e-6, (1e12, 1.0, 1.0204, 8.7)),
        (1e-6, (1e12, 1.0, 1.0)),
        # far in the tail
        (3000.0, (1e14, 0.19, 0.19)),
    ],
)
def test_functions_with_a_very_fast_stage_are_exact_2160(x, rates):
    exact = _in_400_digits(x, rates)
    for order in itertools.permutations(rates):
        for name in FUNCTIONS:
            value = getattr(Hypoexponential, name)(x, *order)
            assert value == pytest.approx(exact[name], rel=1e-12, abs=0), (
                name,
                order,
            )


def test_functions_where_the_steps_are_subnormal_2160():
    # At this rate the first step of the matrix exponential, half of one
    # over the rate, is below the least normal double and has fewer digits:
    # df is off by 1.2e-12, where every function was nan
    x, rates = 0.01, (1.7e308, 0.19, 0.19)
    exact = _in_400_digits(x, rates)
    for name in FUNCTIONS:
        value = getattr(Hypoexponential, name)(x, *rates)
        assert value == pytest.approx(exact[name], rel=1e-11, abs=0), name


@pytest.mark.parametrize("name", ["log_sf", "log_ff", "log_df"])
@pytest.mark.parametrize("x", [1e-3, 2.0, 40.0])
def test_gradients_with_a_very_fast_stage_2160(name, x):
    # the fast stage changes nothing a double holds, so the gradients are
    # those without it, and the one in its own rate is 0
    slow = np.array([0.19, 0.31])
    function = getattr(Hypoexponential, name)

    def in_rates(rates):
        return function(x, *[rates[i] for i in range(len(rates))])

    want = grad(in_rates)(slow)
    want_x = grad(lambda t: function(t, *slow))(x)
    for at in range(3):
        rates = np.insert(slow, at, 1e20)
        got = grad(in_rates)(rates)
        assert np.delete(got, at) == pytest.approx(want, rel=1e-11)
        assert abs(got[at]) * 1e20 < 1e-12
        got_x = grad(lambda t: function(t, *rates))(x)
        assert got_x == pytest.approx(want_x, rel=1e-11)


# -- the mean residual life in closed form (#2043) ---------------------------


def _mrl_in_400_digits(x, rates):
    """The integral of R past ``x`` over R(x), from the partial fractions,
    equal rates moved apart by parts in 1e60 (as ``_in_400_digits``)."""
    with localcontext() as context:
        context.prec = 400
        context.Emin, context.Emax = -(10**15), 10**15
        x = Decimal(float(x))
        r = [
            Decimal(float(v)) * (1 + Decimal(i).scaleb(-60))
            for i, v in enumerate(rates)
        ]
        area = sf = Decimal(0)
        for i, own in enumerate(r):
            term = (-(own - min(r)) * x).exp()
            for j, other in enumerate(r):
                if j != i:
                    term *= other / (other - own)
            area += term / own
            sf += term
        return float(area / sf)


@pytest.mark.parametrize(
    "rates",
    [
        (0.3,),
        (0.2, 0.7),
        (0.21, 0.21),
        (0.2, 0.2 * (1 + 1e-9), 3.0),
        (0.3, 0.3, 0.3),
        (1e14, 0.19, 0.19),
        (1e300, 0.19, 0.5),
        (0.1, 0.3, 1.0, 4.0),
    ],
)
def test_2043_the_mean_residual_life_is_exact(rates, monkeypatch):
    # From the stages' probabilities, not the integral of 482 calls of the
    # survival function, which a likelihood-ratio bound repeated for a minute
    def integral(self, x, *params):
        raise AssertionError("the integral was taken")

    monkeypatch.setattr(ParametricFitter, "_mrl_inside", integral)
    times = [1e-6, 0.5, 8.0, 40.0, 3000.0]
    for order in itertools.permutations(rates):
        got = Hypoexponential.mrl(times, *order)
        want = [_mrl_in_400_digits(x, rates) for x in times]
        np.testing.assert_allclose(got, want, rtol=1e-13)
    # at 0 it is the mean, and past the support's end there is none
    got = Hypoexponential.mrl([0.0, np.inf, np.nan], *rates)
    assert got[0] == pytest.approx(Hypoexponential.mean(*rates), rel=1e-15)
    assert np.isnan(got[1:]).all()


def test_2043_a_likelihood_ratio_bound_on_the_mean_residual_life():
    # The region's ends: held there, with the other rate refitted, the
    # likelihood has fallen by the chi-squared quantile
    x = Hypoexponential.random(60, 0.2, 0.5, random_state=4)
    model = Hypoexponential.fit(x, stages=2)
    ends = np.ravel(model.mrl_cb([8.0], method="lr"))
    assert ends[0] < model.mrl([8.0])[0] < ends[1]

    def dropped(share, held):
        # (the scale, by bisection, that gives the mean residual life held)
        shape = np.array([1.0, np.exp(share)])
        scale = optimize.brentq(
            lambda s: _mrl_in_400_digits(8.0, s * shape) - held, 1e-3, 1e2
        )
        fit = np.sum(Hypoexponential.log_df(x, *(scale * shape)))
        return 2 * (-fit - model.neg_ll())

    for end in ends:
        best = min(
            optimize.minimize_scalar(
                dropped, bounds=(low, low + 3.0), args=(end,), method="bounded"
            ).fun
            for low in (0.0, 3.0)
        )
        assert best == pytest.approx(stats.chi2.ppf(0.95, 1), abs=1e-4)


def test_2043_a_point_is_the_same_alone_and_among_others():
    # The points of a call are squared together, each as often as it needs
    x = np.array([40.0, 1.5, 900.0, 5.2, 1.5, 11.0, 7000.0, 0.2, 300.0])
    for rates in ((0.21, 0.21), (0.2, 0.21, 6.0), (1e14, 0.19, 0.19)):
        for name in FUNCTIONS:
            function = getattr(Hypoexponential, name)
            alone = [function(t, *rates) for t in x]
            np.testing.assert_array_equal(function(x, *rates), alone)


# -- far past the end of the life (#2269) -------------------------------------


def _from_exact_fractions(x, rates):
    """The functions at ``x`` from the partial fractions of the transform
    ``prod_j r_j / (s + r_j)``, whose coefficients, repeated rates' too, are
    exact rational numbers: a stage rate ``a`` that comes ``p`` times gives
    ``c_i / (s + a)^i`` for ``i`` to ``p``. Only the exponentials and logs
    are rounded, to 300 digits."""
    count = Counter(Fraction(float(r)) for r in rates)
    x, least = Fraction(float(x)), min(count)
    with localcontext() as context:
        context.prec = 300
        context.Emin, context.Emax = -(10**17), 10**17

        def decimal(v):
            return Decimal(v.numerator) / Decimal(v.denominator)

        f = R = Decimal(0)
        for a, p in count.items():
            # the Taylor series of the other rates' factors at s = -a
            series = [a**p] + [Fraction(0)] * (p - 1)
            for b in (b for b in count.elements() if b != a):
                factor = [b / (b - a) * (-1 / (b - a)) ** n for n in range(p)]
                series = [
                    sum(series[i] * factor[n - i] for i in range(n + 1))
                    for n in range(p)
                ]
            power = [Fraction(1)]
            for j in range(1, p):
                power.append(power[-1] * x / j)
            density = survival = Fraction(0)
            for i in range(1, p + 1):
                c = series[p - i]
                density += c * power[i - 1]
                survival += c * sum(power[j] / a ** (i - j) for j in range(i))
            e = (-decimal((a - least) * x)).exp()
            f, R = f + e * decimal(density), R + e * decimal(survival)
        shared = decimal(least * x)
        return {
            "hf": float(f / R),
            "Hf": float(shared - R.ln()),
            "log_df": float(f.ln() - shared),
        }


@pytest.mark.parametrize(
    "rates, times",
    [
        # three slow stages: the entries grow as x^2, and were nan once that
        # passed the largest double; the hazard was off from 1e13 (0.15% at
        # 1e17), and 1 for 0.001 at 1e20
        ([1.0, 1.0, 1.0, 1000.0], [1e6, 1e13, 1e18, 1e155, 1e200, 1e308]),
        ([1.0, 1.0, 1.0, 0.001], [1e6, 1e13, 1e17, 1e20, 1e308]),
        # the issue's rates
        ([1.0, 1.0, 1000.0, 1000.0], [1e2, 1e18, 1e19, 1e300]),
        # many stages: nan, or a cumulative hazard of 34 for 5e7, from some
        # hundreds of mean lives
        ([1.0] * 50, [5e4, 5e7, 1e12, 1e25]),
        ([1.0] * 100, [3e4, 5e4, 1e5, 1e18]),
        # slow and fast stages in turn, and a slow one next to others
        ([0.3, 7.0, 0.3] * 10, [1e4, 1e9, 1e16, 1e40]),
        ([0.5] * 22 + [0.5 * (1 + 2.0**-30)] * 3, [1e4, 1e9, 1e16, 1e40]),
    ],
)
def test_issue_2269_far_past_the_end_of_the_life(rates, times):
    x = np.array(times)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = {
            fn: getattr(Hypoexponential, fn)(x, *rates)
            for fn in ("sf", "ff", "df", "hf", "Hf", "log_ff", "log_df")
        }
    exact = [_from_exact_fractions(t, rates) for t in times]
    for fn in ("hf", "Hf", "log_df"):
        want = np.array([values[fn] for values in exact])
        assert np.allclose(got[fn], want, rtol=1e-13, atol=0), fn
    gone = got["Hf"] > 800
    assert gone[1:].all()
    assert (got["sf"][gone] == 0).all() and (got["df"][gone] == 0).all()
    assert (got["ff"][gone] == 1).all() and (got["log_ff"][gone] == 0).all()


def test_issue_2269_the_mean_residual_life_far_out():
    # once it is in the last of its slowest stages, that one's mean and those
    # of the stages after it; nan before with 50 stages from 1e6 mean lives
    for rates, want in (([1.0] * 50, 1.0), ([1.0, 1.0, 0.001], 1000.0)):
        model = Hypoexponential.from_params(rates)
        got = model.mrl(np.array([1e17, 1e18, 1e25, 1e200, 1e307]))
        assert np.allclose(got, want, rtol=1e-12, atol=0)
