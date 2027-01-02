"""Accelerated Life (parameter-substitution) fitting.

Guards the life-parameter map that couples each distribution to its
stress-relationship life model, and checks that an Exponential Accelerated
Life model fits and recovers the underlying stress-life relationship (a
regression: its life parameter was mis-named ``"lambda"`` where the
distribution actually calls it ``"failure_rate"``, so the fit raised
``KeyError: 'lambda'``).
"""

import warnings

import numpy as np
import pytest

import surpyval
from surpyval import (
    AcceleratedLife,
    Exponential,
    Gamma,
    GammaFrailty,
    LogNormal,
    Weibull,
)
from surpyval.life_models import (
    Eyring,
    InverseExponential,
    InverseEyring,
    Power,
)
from surpyval.tests._helpers import (
    finite_difference_covariance,
    fitted_accelerated_life_model,
    no_warnings,
)
from surpyval.univariate.parametric.fitters.runaway import (
    search_derivatives,
)
from surpyval.univariate.regression import (
    DualPower,
    ExponentialLifeModel,
    InversePower,
    Linear,
)
from surpyval.univariate.regression._fit_skeleton import newton_gain
from surpyval.univariate.regression.accelerated_life.accelerated_life import (
    _LIFE_PARAM_MAP,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def test_life_param_map_names_a_real_parameter():
    # Every distribution's declared life parameter must be one of that
    # distribution's actual parameters, or ``fit`` fails when it looks the
    # index up in ``param_map``.
    for dist_name, (life_param, _, _) in _LIFE_PARAM_MAP.items():
        dist = getattr(surpyval, dist_name)
        assert life_param in dist.parameter_names, (
            f"{dist_name} life parameter {life_param!r} is not in "
            f"{dist.parameter_names}"
        )


def _al_stress_data(phi, stresses, per=400, seed=0):
    rng = np.random.default_rng(seed)
    xs, Zs = [], []
    for s in stresses:
        xs.append(rng.exponential(phi(s), per))
        Zs.append(np.full(per, s))
    x = np.concatenate(xs)
    Z = np.concatenate(Zs).reshape(-1, 1)
    return x, Z


def test_exponential_accelerated_life_fits_and_recovers():
    # Exponential lifetimes whose mean life follows a power law in the stress.
    stresses = [1.0, 2.0, 4.0, 8.0]

    def true_life(s):
        return 2000.0 * s**-1.5

    x, Z = _al_stress_data(true_life, stresses)

    # Must not raise (previously KeyError: 'lambda').
    model = AcceleratedLife(Exponential, Power).fit(x=x, Z=Z)

    # The fitted model's mean life at each stress (= 1 / failure_rate) should
    # recover the true power-law life within sampling error.
    for s in stresses:
        rate = np.ravel(
            model.model.param_transform(
                model.reg_model.phi(np.array([[s]]), *model.phi_params)
            )
        )[0]
        assert np.isclose(1.0 / rate, true_life(s), rtol=0.15)


def test_exponential_accelerated_life_round_trips():
    stresses = [1.0, 2.0, 4.0, 8.0]
    x, Z = _al_stress_data(lambda s: 2000.0 * s**-1.5, stresses, seed=1)
    model = AcceleratedLife(Exponential, Power).fit(x=x, Z=Z)

    restored = surpyval.from_dict(model.to_dict())
    xq = np.linspace(1.0, 500.0, 10)
    Zq = np.full((xq.size, 1), 2.0)
    assert np.allclose(model.sf(xq, Zq), restored.sf(xq, Zq), equal_nan=True)


def test_weibull_accelerated_life_still_fits():
    # A guard that the fix did not disturb the other (already-working)
    # distributions.
    stresses = [1.0, 2.0, 4.0, 8.0]
    rng = np.random.default_rng(2)
    xs, Zs = [], []
    for s in stresses:
        life = 500.0 * s**-1.0
        xs.append(life * rng.weibull(2.2, 200))
        Zs.append(np.full(200, s))
    x = np.concatenate(xs)
    Z = np.concatenate(Zs).reshape(-1, 1)

    model = AcceleratedLife(Weibull, Power).fit(x=x, Z=Z)
    assert np.all(np.isfinite(model.params))


def test_gamma_life_is_the_reciprocal_of_its_rate():
    # Gamma's beta is a rate, like the Exponential's failure_rate, so the
    # life model must enter through 1 / life. With shape 1 the Gamma is
    # the Exponential, so on exponential data the two agree.
    from surpyval import AcceleratedLife, Exponential, Gamma
    from surpyval.life_models import InversePower

    rng = np.random.default_rng(0)
    stress = np.repeat([1.0, 2.0, 4.0], 60)
    x = rng.exponential(1000 * stress**-1.5)
    expo = AcceleratedLife(Exponential, InversePower).fit(x, Z=stress)
    gamma = AcceleratedLife(Gamma, InversePower).fit(x, Z=stress)
    assert gamma.params[0] == pytest.approx(1.0, abs=0.05)
    assert gamma.params[2:] == pytest.approx(expo.params[1:], rel=0.02)


# -- #489: the substituted life parameter, parameter_names, one stress level


def _weibull_power(levels=(20.0, 30.0, 40.0)):
    rng = np.random.default_rng(1)
    stress = np.repeat(levels, 40)
    x = 10 * rng.weibull(3, stress.size) * (100.0 / stress)
    return x, stress


def test_repr_does_not_show_the_life_parameter_as_a_fitted_value():
    # It printed "alpha: 1.0", read as a characteristic life of 1
    x, stress = _weibull_power()
    model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    text = repr(model)
    assert "alpha: 1.0" not in text
    assert "alpha: L(Z) of the Power life model" in text
    # The fitted parameters are the rows of the tables (#484).
    index = model.summary().index
    assert ("baseline", "beta") in index and ("life model", "n") in index
    assert ("baseline", "alpha") not in index
    lognormal = AcceleratedLife(surpyval.LogNormal, Power).fit(x, Z=stress)
    assert "mu: ln L(Z) of the Power life model" in repr(lognormal)
    expo = AcceleratedLife(Exponential, Power).fit(x, Z=stress)
    assert "failure_rate: 1 / L(Z)" in repr(expo)


def test_parameter_names_and_life_parameter():
    x, stress = _weibull_power()
    model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    assert model.parameter_names == ["alpha", "beta", "a", "n"]
    assert len(model.parameter_names) == model.params.size
    assert model.life_parameter == "alpha"
    restored = surpyval.from_dict(model.to_dict())
    assert restored.parameter_names == model.parameter_names
    assert restored.life_parameter == "alpha"
    assert "alpha: L(Z)" in repr(restored)
    # the other regression families have parameter_names and no life parameter
    ph = surpyval.WeibullPH.fit(x, stress.reshape(-1, 1))
    assert ph.parameter_names == ["alpha", "beta", "coef_0"]
    assert ph.life_parameter is None


def test_fitter_parameter_names_mirror_the_distribution():
    # The accelerated-life fitter names its distribution's parameters like
    # the other fitters (consolidation sweep); ``param_names``, deprecated
    # in v0.22, is removed in v0.23.
    fitter = AcceleratedLife(Weibull, Power)
    assert fitter.parameter_names == ["alpha", "beta"]
    assert not hasattr(fitter, "param_names")


def test_param_cb_refuses_the_life_parameter():
    x, stress = _weibull_power()
    model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    with pytest.raises(ValueError, match="not a parameter.*a, n"):
        model.param_cb("alpha")
    lo, hi = model.param_cb("n")
    assert lo < model.params[3] < hi


def test_one_stress_level_says_why():
    # It said "Insufficient data at separate Z values. Try manually
    # setting initial guess using 'init'"; no init identifies (a, n).
    x, stress = _weibull_power(levels=(20.0,))
    with pytest.raises(ValueError, match="at least two distinct stress"):
        AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    with pytest.raises(ValueError, match="`init`"):
        AcceleratedLife(Weibull, Power).fit(x, Z=stress, fixed={"n": -1.0})


def test_one_stress_level_with_init_warns_not_identifiable():
    x, stress = _weibull_power(levels=(20.0,))
    with pytest.warns(UserWarning, match="not identifiable") as record:
        AcceleratedLife(Weibull, Power).fit(
            x, Z=stress, init=[1.0, 3.0, 500.0, -1.0]
        )
    assert [w.filename for w in record] == [__file__]
    # with n fixed, one level identifies a: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = AcceleratedLife(Weibull, Power).fit(
            x, Z=stress, init=[1.0, 3.0, 500.0, -1.0], fixed={"n": -1.0}
        )
    # the life at stress 20 is a * 20**n, about 10 * 100 / 20 = 50
    assert model.params[2] / 20.0 == pytest.approx(50.0, rel=0.1)


# ---------------------------------------------------------------------------
# Refit and ``fixed`` (#261).
# ---------------------------------------------------------------------------


def test_accelerated_life_refit_and_fixed():
    np.random.seed(4)
    stress = np.repeat([1.0, 2.0, 3.0, 4.0], 50)
    x = (100 / stress) * (-np.log(np.random.uniform(size=len(stress)))) ** (
        1 / 3
    )
    fitter = AcceleratedLife(Weibull, Power)
    m1 = fitter.fit(x, Z=stress)  # 1-D stress vector (#261)
    assert np.isfinite(np.atleast_1d(m1.sf([50.0], np.array([1.0])))).all()
    # A second fit on the same fitter instance used to corrupt the
    # parameter map; and user-fixed parameters were dropped from
    # ``model.fixed`` so SEs were reported for constrained parameters.
    m2 = fitter.fit(x, Z=stress, fixed={"beta": 3.0})
    assert "beta" in m2.fixed
    assert m2.params[1] == pytest.approx(3.0, abs=1e-9)


# ---------------------------------------------------------------------------
# ``random()`` size per stress; ``k`` excludes the placeholder.
# ---------------------------------------------------------------------------


def test_accelerated_life_random_size_per_stress():
    model = fitted_accelerated_life_model()
    # A pair of stresses gives size draws at each: 2 * size, never size**2
    # (the old uniform (low, high) option drew size stresses and then size
    # draws at each).
    for Zq in ((1.0, 2.0), [1.0, 2.0], [[1.0], [2.0]]):
        draws, rows = model.model.random(3, Zq, *model.params)
        assert draws.shape == (6,)
        assert rows.shape == (6, 1)
    draws, rows = model.random(3, 2.0)
    assert draws.shape == (3,)
    assert np.all(rows == 2.0)


def test_accelerated_life_k_excludes_placeholder():
    model = fitted_accelerated_life_model()
    assert len(model.params) == 4
    assert model.k == 3
    assert model.aic() == pytest.approx(2 * 3 + 2 * model.neg_ll())


# ---------------------------------------------------------------------------
# Covariate shapes, a tiny parameter's covariance, the life
# models' starts and stresses, and ragged ``x``.
# ---------------------------------------------------------------------------


def test_two_stress_accelerated_life_accepts_a_1d_row():
    rng = np.random.default_rng(0)
    T = np.repeat([300.0, 350.0, 400.0], 30)
    V = np.tile(np.repeat([1.0, 2.0, 3.0], 10), 3)
    x = 100 * rng.weibull(2.0, 90) * (T / 300) ** -2 * V**-1
    model = AcceleratedLife(Weibull, DualPower).fit(
        x, Z=np.column_stack([T, V])
    )
    row = [320.0, 2.0]
    np.testing.assert_allclose(model.sf([5.0], row), model.sf([5.0], [row]))
    np.testing.assert_allclose(model.hf([5.0], row), model.hf([5.0], [row]))
    np.testing.assert_allclose(model.cb([5.0], row), model.cb([5.0], [row]))
    draws, Z_out = model.random(3, row)
    assert draws.shape == (3,) and Z_out.shape == (3, 2)


def test_single_stress_accelerated_life_accepts_a_scalar_stress():
    stress = np.repeat([300.0, 350.0, 400.0], 30)
    rng = np.random.default_rng(0)
    x = rng.weibull(2.0, 90) * 1e-3 * np.exp(3000 / stress)
    model = AcceleratedLife(Weibull, ExponentialLifeModel).fit(x, Z=stress)
    np.testing.assert_allclose(
        model.sf([10.0, 5.0], 300.0), model.sf([10.0, 5.0], [300.0, 300.0])
    )
    np.testing.assert_allclose(
        model.cb([10.0, 5.0], 300.0), model.cb([10.0, 5.0], [300.0, 300.0])
    )


def _arrhenius_data() -> tuple:
    stress = np.repeat([300.0, 350.0, 400.0], 40)
    rng = np.random.default_rng(0)
    x = rng.weibull(2.0, 120) * 1e-3 * np.exp(3000 / stress)
    return x, stress


def test_accelerated_life_covariance_with_tiny_parameter():
    x, stress = _arrhenius_data()
    model = AcceleratedLife(Weibull, InversePower).fit(x, Z=stress)
    assert model.params[2] < 1e-15
    se = model.standard_errors()
    assert np.all(np.isfinite(se))
    power = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    # InversePower's n is Power's -n, with the same standard error.
    assert se[3] == pytest.approx(power.standard_errors()[3], rel=1e-2)
    restored = surpyval.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.standard_errors(), se)


def test_power_life_model_refuses_non_positive_stress(capfd):
    x, stress = _arrhenius_data()
    with pytest.raises(ValueError, match="strictly positive stresses"):
        AcceleratedLife(Weibull, Power).fit(x, Z=stress - 350)
    assert capfd.readouterr().err == ""


def _celsius_data(levels: list) -> tuple:
    TC = np.repeat(levels, 20)
    rng = np.random.default_rng(1)
    x = 1e-3 * np.exp(5000 / (TC + 273.15)) * rng.weibull(2.0, TC.size)
    return x, TC


@pytest.mark.parametrize(
    "life_model",
    [ExponentialLifeModel, InverseExponential, Eyring, InverseEyring],
)
@pytest.mark.parametrize("levels", [[0.0, 25.0, 50.0], [-40.0, 25.0, 85.0]])
def test_arrhenius_life_models_refuse_non_positive_kelvin(
    capfd, life_model, levels
):
    # A 0 degrees Celsius level crashed inside LAPACK; a negative one fitted
    # a nonsense activation energy in silence (#654).
    x, TC = _celsius_data(levels)
    with pytest.raises(ValueError, match="kelvin") as info:
        AcceleratedLife(Weibull, life_model).fit(x=x, Z=TC)
    assert "Z + 273.15" in str(info.value)
    assert capfd.readouterr().err == ""


def test_arrhenius_life_model_warns_below_200_kelvin():
    x, TC = _celsius_data([20.0, 85.0, 125.0])
    with pytest.warns(UserWarning, match="Did you pass degrees Celsius"):
        AcceleratedLife(Weibull, ExponentialLifeModel).fit(x=x, Z=TC)
    model = no_warnings(
        AcceleratedLife(Weibull, ExponentialLifeModel).fit, x=x, Z=TC + 273.15
    )
    assert model.params[2] == pytest.approx(5000, rel=0.1)


@pytest.mark.parametrize("dist", [Weibull, LogNormal, Exponential, Gamma])
def test_linear_life_model_finds_a_feasible_start(dist):
    x, stress = _arrhenius_data()
    model = AcceleratedLife(dist, Linear).fit(x, Z=stress)
    assert np.all(model.phi(np.array([300.0, 350.0, 400.0])) > 0)
    assert np.isfinite(model.neg_ll())


def test_accelerated_life_and_gamma_frailty_accept_ragged_x():
    x = [10, [11, 13], 12, 9, [20, 25], 30, 14, 15, 16]
    c = [0, 2, 0, 0, 2, 0, 0, 0, 0]
    model = AcceleratedLife(Weibull, Power).fit(
        x, Z=[1, 1, 1, 2, 2, 2, 3, 3, 3], c=c
    )
    assert np.all(np.isfinite(model.params))
    # The frailty fit reads the ragged form as the two columns it stands for.
    groups = [0, 0, 0, 0, 0, 1, 1, 1, 1]
    ragged = GammaFrailty.fit(x, groups=groups, c=c)
    ends = np.array([xi if isinstance(xi, list) else [xi, xi] for xi in x])
    np.testing.assert_allclose(
        ragged.dist_params,
        GammaFrailty.fit(ends, groups=groups, c=c).dist_params,
    )
    exact = [10, 11, 12, 9, 20, 30, 14, 15, 16, 3]
    two_col = np.column_stack([exact, exact])
    groups = [0] * 5 + [1] * 5
    np.testing.assert_allclose(
        GammaFrailty.fit(two_col, groups=groups).dist_params,
        GammaFrailty.fit(exact, groups=groups).dist_params,
    )


#: The warning of an Arrhenius life model whose stresses are all below
#: 200 K (#654), which these tests' unitless stresses give.
_BELOW_200_KELVIN = "Every stress in column"


def _separated_stress_data():
    """Two stress levels, no failure at the higher: the life there has no
    finite estimate, so neither has the life model's."""
    rng = np.random.default_rng(3)
    x = np.r_[Weibull.random(30, 10, 3, random_state=rng), np.full(30, 12.0)]
    c = np.r_[np.zeros(30), np.ones(30)]
    return x, np.repeat([20.0, 40.0], 30), c


@pytest.mark.parametrize(
    "life_model", [Power, InversePower, ExponentialLifeModel]
)
def test_555_separated_stresses_warn_no_finite_maximum_once(life_model):
    # The life-model parameters ran off (Power's n to 17, a to 3e-22)
    # silently, or with the unverified-maximum warning (InversePower).
    # Such data are refused before the search, and where the fit is wanted
    # all the same it warns as the other regressions do, once, at the caller.
    x, stress, c = _separated_stress_data()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message=_BELOW_200_KELVIN)
        with pytest.raises(NoFiniteMaximumError, match="life-model param"):
            AcceleratedLife(Weibull, life_model).fit(x, Z=stress, c=c)
    assert not w
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # ExponentialLifeModel on a stress that is not a temperature (#654)
        warnings.filterwarnings("ignore", message=_BELOW_200_KELVIN)
        with fit_anyway():
            AcceleratedLife(Weibull, life_model).fit(x, Z=stress, c=c)
    assert len(w) == 1, [str(a.message) for a in w]
    assert str(w[0].message).startswith(
        "No finite maximum: the likelihood keeps increasing as "
        "coefficient(s) ["
    )
    assert w[0].filename == __file__


def _three_stresses():
    np.random.seed(1)
    stress = np.repeat([20.0, 30.0, 40.0], 40)
    return Weibull.random(120, 10, 3) * (100.0 / stress), stress


@pytest.mark.parametrize("dist", [Weibull, LogNormal])
@pytest.mark.parametrize(
    "life_model", [Power, InversePower, ExponentialLifeModel, Eyring]
)
def test_555_the_covariance_is_the_exact_information(dist, life_model):
    # The covariance was a numerical Hessian, 2e-5 to 2e-4 (relative to
    # the standard errors) from a Richardson-extrapolated one; it is now
    # the exact information of the fit, which agrees with that to 1e-7.
    # (Through np.where, autograd's Hessian of a LogNormal model was 6e-3
    # off: see ParameterSubstitutionFitter._dist_params_at.)
    x, stress = _three_stresses()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # ExponentialLifeModel on a stress that is not a temperature (#654)
        warnings.filterwarnings("ignore", message=_BELOW_200_KELVIN)
        model = AcceleratedLife(dist, life_model).fit(x, Z=stress)
    assert model._information is not None
    cov, ref = finite_difference_covariance(model)
    se = np.sqrt(np.diag(ref))
    np.testing.assert_allclose(
        cov / np.outer(se, se), ref / np.outer(se, se), rtol=0, atol=2e-6
    )


def _continuous_stress_data():
    rng = np.random.default_rng(3)
    stress = rng.uniform(20.0, 40.0, 120)
    x = Weibull.random(120, 10.0, 3.0, random_state=4) * (100.0 / stress)
    c = (rng.uniform(size=120) < 0.2).astype(int)
    return x, stress, c


def test_592_life_found_once_per_evaluation(monkeypatch):
    # Every row's life is found in one call of the life model, however
    # many distinct stresses there are: the distribution used to be
    # evaluated over every row once per distinct stress (120 here), and
    # the life model called as often.
    from surpyval.utils.surpyval_data import SurpyvalData

    x, stress, c = _continuous_stress_data()
    fitter = AcceleratedLife(Weibull, Power)
    data = SurpyvalData(x=x, c=c, group_and_sort=False)
    data.add_covariates(stress.reshape(-1, 1))
    calls = []
    original = fitter.phi

    def counted(Z, *params):
        calls.append(np.shape(Z))
        return original(Z, *params)

    monkeypatch.setattr(fitter, "phi", counted)
    value = fitter.neg_ll(data, 1.0, 3.0, 1000.0, -1.0)
    assert np.isfinite(value)
    # (log_df takes hf and Hf at the failures, log_sf Hf at the survivors)
    assert len(calls) <= 3


class _RowWiseLife(surpyval.life_models.LifeModel):
    """``Power`` written for a single stress row, as a custom life model
    may be: it reads the row's one stress as ``Z[0]``."""

    def __init__(self):
        super().__init__(
            "RowWise", {"a": 0, "n": 1}, ((0, None), (None, None))
        )

    def phi(self, Z, *params):
        return params[0] * Z[0] ** params[1]

    def phi_init(self, life, Z):
        return Power.phi_init(life, Z)


def test_592_a_custom_life_model_is_called_per_stress_row():
    # A custom life model is not given a matrix of rows (``phi_takes_rows``
    # is False): it gives the same likelihood, gradient and fit as the
    # built-in one.
    from autograd import jacobian

    from surpyval.utils.surpyval_data import SurpyvalData

    x, stress, c = _continuous_stress_data()
    built_in = AcceleratedLife(Weibull, Power)
    custom = AcceleratedLife(Weibull, _RowWiseLife())
    assert Power.phi_takes_rows and not _RowWiseLife().phi_takes_rows
    data = SurpyvalData(x=x, c=c, group_and_sort=False)
    data.add_covariates(stress.reshape(-1, 1))
    p = np.array([1.0, 3.0, 1000.0, -1.0])
    np.testing.assert_allclose(
        custom.neg_ll(data, *p), built_in.neg_ll(data, *p), rtol=1e-12
    )
    np.testing.assert_allclose(
        jacobian(lambda v: custom.neg_ll(data, *v))(p),
        jacobian(lambda v: built_in.neg_ll(data, *v))(p),
        rtol=1e-10,
    )
    a = built_in.fit(x, stress, c=c)
    b = custom.fit(x, stress, c=c)
    np.testing.assert_allclose(b.params, a.params, rtol=1e-6)


def test_592_a_missing_stress_is_nan_and_leaves_the_others():
    # A row with a missing stress is nan; the other rows, and the bounds
    # whose gradients pass through every row's life, are as without it.
    x, stress, c = _continuous_stress_data()
    model = AcceleratedLife(Weibull, Power).fit(x, stress, c=c)
    Z = np.array([25.0, np.nan, 35.0])
    q = np.array([2.0, 2.0, 3.0])
    sf = model.sf(q, Z)
    assert np.isnan(sf[1])
    np.testing.assert_array_equal(sf[[0, 2]], model.sf(q[[0, 2]], Z[[0, 2]]))
    cb = model.cb(q, Z)
    assert np.all(np.isnan(cb[1]))
    np.testing.assert_array_equal(cb[[0, 2]], model.cb(q[[0, 2]], Z[[0, 2]]))


def _arrhenius_b_data() -> tuple:
    k = 8.617333e-5
    a = 0.7 / k
    T = np.repeat([358.15, 378.15, 398.15], 30)
    b = 1000 * np.exp(-a / 398.15)
    rng = np.random.default_rng(1)
    x = b * np.exp(a / T) * rng.weibull(2.2, T.size)
    c = (x > 6000).astype(int)
    return np.minimum(x, 6000), c, T


def test_wald_bound_on_a_positive_life_model_parameter_is_log_scale():
    # Arrhenius's b is bounded (0, None): its Wald bound went below zero,
    # [-3.5e-06, 7.0e-06] for b = 1.75e-06 (#655).
    x, c, T = _arrhenius_b_data()
    model = AcceleratedLife(Weibull, ExponentialLifeModel).fit(x, Z=T, c=c)
    b = model.params[3]
    se = model.standard_errors()[3]
    lower, upper = model.param_cb("b")
    assert 0 < lower < b < upper
    # Symmetric on the log scale, with the delta-method se of log b.
    np.testing.assert_allclose(
        [np.log(lower), np.log(upper)],
        np.log(b) + np.array([-1, 1]) * 1.959963984540054 * se / b,
    )
    assert model.summary().loc[("life model", "b"), "coef lower 95%"] > 0
    # The unbounded a keeps its linear-scale bound.
    lo_a, hi_a = model.param_cb("a")
    assert (lo_a + hi_a) / 2 == pytest.approx(model.params[2])
    restored = surpyval.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.param_cb("b"), [lower, upper])


def test_regression_bounds_accept_method_none():
    # None means the default, as for the univariate models (#655).
    x, c, T = _arrhenius_b_data()
    model = AcceleratedLife(Weibull, ExponentialLifeModel).fit(x, Z=T, c=c)
    np.testing.assert_array_equal(
        model.param_cb("b", method=None), model.param_cb("b")
    )
    np.testing.assert_array_equal(
        model.cb(5000.0, 378.15, method=None), model.cb(5000.0, 378.15)
    )
    np.testing.assert_array_equal(
        model.quantile_cb(0.1, 378.15, method=None),
        model.quantile_cb(0.1, 378.15),
    )
    po = surpyval.ProportionalOdds.fit(x, T - 378.15, c=c)
    np.testing.assert_array_equal(
        po.param_cb("coef_0", method=None), po.param_cb("coef_0")
    )


@pytest.mark.parametrize("seed", range(6))
def test_746_the_fit_does_not_depend_on_the_row_order(seed):
    # The fit runs on its rows sorted by every column (canonical_order),
    # as the PH, AFT and PO fits do (#728), so it is the same to the last
    # digit in any order. Before, on small random designs like these, the
    # answers moved with the order by up to 1e-7 where verified, and by 5%
    # where a level with only censored rows ran off (seed 3, whose data are
    # otherwise refused).
    rng = np.random.default_rng(seed)
    dist = (Weibull, LogNormal, Exponential)[seed % 3]
    life_model = (Power, ExponentialLifeModel)[seed // 3]
    levels = rng.choice([300.0, 330.0, 360.0, 400.0], size=3, replace=False)
    Z = rng.choice(levels, 10)
    Z[:3] = levels
    x = np.round(rng.exponential(10, 10) * np.exp(1500 / Z - 1500 / 330), 1)
    x = x + 0.1
    c = (rng.uniform(size=10) < 0.3).astype(int)
    if seed % 2:
        c[Z == levels[0]] = 1
    n = rng.integers(1, 4, 10)
    fits = []
    for order in (np.arange(10), rng.permutation(10)):
        with warnings.catch_warnings(record=True) as w, fit_anyway():
            warnings.simplefilter("always")
            model = AcceleratedLife(dist, life_model).fit(
                x[order], Z=Z[order], c=c[order], n=n[order]
            )
        fits.append((model, [str(m.message) for m in w]))
    (a, wa), (b, wb) = fits
    np.testing.assert_array_equal(a.params, b.params)
    assert (a.maximum, a.neg_ll(), wa) == (b.maximum, b.neg_ll(), wb)
    # model.data keeps the rows in the order the fit ran them
    np.testing.assert_array_equal(a.data.x, b.data.x)
    np.testing.assert_array_equal(a.data.Z, b.data.Z)
    assert np.all(np.diff(a.data.x) >= 0)


@pytest.mark.parametrize("seed", range(6))
def test_760_the_fit_ends_at_its_maximum(seed):
    # The search is finished by the Newton steps of the other parametric
    # regressions (newton_finish, #758), all the way to the rounding of
    # the log-likelihood: what is left to gain at the answer is rounding.
    rng = np.random.default_rng(seed)
    dist = (Weibull, LogNormal, Exponential)[seed % 3]
    life_model = (Power, ExponentialLifeModel)[seed // 3]
    levels = rng.choice([300.0, 330.0, 360.0, 400.0], size=3, replace=False)
    Z = rng.choice(levels, 20)
    Z[:3] = levels
    x = np.round(rng.exponential(10, 20) * np.exp(1500 / Z - 1500 / 330), 1)
    c = (rng.uniform(size=20) < 0.3).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AcceleratedLife(dist, life_model).fit(x + 0.1, Z=Z, c=c)
    assert model.maximum == "verified"
    at = model.res.x
    derivatives = search_derivatives(model.fun, at)
    gain = newton_gain(at, derivatives, list(range(at.size)))
    assert gain <= 1e-11 * max(1.0, abs(model.res.fun))


# -- the polish where autograd's Hessian is nan (audit W-X1) -----------------


def _late_entries(seed):
    """60 Weibull lifetimes at a power-law stress (1 to 3), a third with a
    late entry and the rest entering at 0 (``tl = 0``, the support's lower
    end, where the Hessian of ``log_sf`` is nan), censored at 12."""
    rng = np.random.default_rng(seed)
    stress = rng.uniform(1.0, 3.0, 60)
    life = 10.0 * stress**-1.2 * rng.weibull(1.8, 60)
    tl = np.where(rng.uniform(size=60) < 1 / 3, 0.2, 0.0)
    life = np.maximum(life, tl + 0.05)
    c = (life > 12.0).astype(int)
    return np.minimum(life, 12.0), stress, c, tl


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fits_with_entries_at_zero_reach_one_maximum(seed):
    """audit W-X1: with rows entering at 0 the search stopped short (a
    gradient of about 2e-4 left), so fits that should reach the same
    maximum differed by 1e-5. The polish takes each to it: unit weights
    against none, and counts against repeated rows, agree to 1e-7."""
    import surpyval as sp

    x, s, c, tl = _late_entries(seed)
    fitter = sp.AcceleratedLife(sp.Weibull, sp.life_models.Power)
    plain = fitter.fit(x, s, c=c, tl=tl)
    unit = fitter.fit(x, s, c=c, tl=tl, w=np.ones(x.size))
    assert plain.maximum == unit.maximum == "verified"
    np.testing.assert_allclose(unit.params, plain.params, rtol=1e-7)
    rows = np.repeat(np.arange(x.size), 2)
    repeated = fitter.fit(x[rows], s[rows], c=c[rows], tl=tl[rows])
    counted = fitter.fit(x, s, c=c, tl=tl, n=np.full(x.size, 2))
    np.testing.assert_allclose(counted.params, repeated.params, rtol=1e-7)


# --- User-test findings: MTTF bounds, activation energy, common shape,
# --- life against stress -------------------------------------------------


def _arrhenius_fit(seed=3, levels=(358.15, 378.15, 398.15), each=20):
    rng = np.random.default_rng(seed)
    T = np.repeat(levels, each)
    life = 1e-6 * np.exp(0.7 / 8.617333262e-5 / T)
    x = life * rng.weibull(2.0, T.size)
    return (
        x,
        T,
        surpyval.AcceleratedLife(
            surpyval.Weibull, surpyval.life_models.Arrhenius
        ).fit(x, Z=T),
    )


def test_mean_cb_is_the_closed_form_mean_with_its_delta_method_bound():
    from scipy.special import gamma
    from scipy.stats import norm

    np.random.seed(1)
    stress = np.repeat([20.0, 30.0, 40.0], 40)
    x = surpyval.Weibull.random(120, 10, 3) * (100.0 / stress)
    model = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.Power
    ).fit(x, Z=stress)
    _, shape, a, n = model.params
    mttf = a * 10.0**n * gamma(1 + 1 / shape)
    params, center, cov = model._wald_state(False, None, "wald")
    rows = np.asarray(model._centred(np.array([[10.0]]), center), float)
    assert model._mean_at(rows, params)[0] == pytest.approx(mttf, rel=1e-9)

    # The delta method on log(mean), by hand from the closed form's
    # gradient by central differences.
    def log_mean(q):
        return np.log(model._mean_at(rows, q)[0])

    step = 1e-5 * np.maximum(np.abs(params), 1.0)
    grad = np.array(
        [
            (log_mean(params + e) - log_mean(params - e)) / (2 * e[i])
            for i, e in enumerate(np.diag(step))
        ]
    )
    se = np.sqrt(grad @ cov @ grad)
    z = norm.ppf(0.975)
    expected = mttf * np.exp([-z * se, z * se])
    np.testing.assert_allclose(model.mean_cb(10.0), expected, rtol=1e-6)
    # The tester's workaround, the restricted mean to a far horizon.
    np.testing.assert_allclose(
        model.mean_cb(10.0), model.rmst_cb(1e5, [[10.0]]), rtol=1e-4
    )
    two = model.mean_cb([10.0, 20.0])
    assert two.shape == (2, 2) and two[0, 0] > two[1, 0]
    assert model.mean_cb(10.0, bound="lower") == pytest.approx(
        model.mean_cb(10.0, alpha_ci=0.1)[0], rel=1e-12
    )
    boot = model.mean_cb(10.0, method="bootstrap", n_boot=30, random_state=2)
    assert boot.shape == (2,) and boot[0] < mttf < boot[1]


def test_activation_energy_is_a_times_boltzmanns_constant():
    from surpyval.univariate.regression._accelerated_analysis import (
        BOLTZMANN_EV,
    )

    _, _, model = _arrhenius_fit()
    energy = model.activation_energy()
    a = model.params[model.parameter_names.index("a")]
    assert BOLTZMANN_EV == pytest.approx(8.617333262e-5, rel=1e-10)
    assert energy["kelvin"] == a
    assert energy["activation_energy"] == a * BOLTZMANN_EV
    np.testing.assert_allclose(
        [energy["kelvin_lower"], energy["kelvin_upper"]],
        model.param_cb("a"),
    )
    assert energy["lower"] == energy["kelvin_lower"] * BOLTZMANN_EV
    assert "Activation energy   : 0.6178 eV" in repr(model)
    lr = model.activation_energy(method="lr")
    assert lr["lower"] < lr["activation_energy"] < lr["upper"]
    power = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.Power
    ).fit([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Z=[10.0, 10.0, 10.0, 20, 20, 20])
    with pytest.raises(ValueError, match="no activation energy"):
        power.activation_energy()
    assert "Activation energy" not in repr(power)


def test_activation_energy_of_the_inverse_models_takes_the_sign():
    x, T, _ = _arrhenius_fit()
    inverse = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.InverseExponential
    ).fit(x, Z=T)
    direct = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.Arrhenius
    ).fit(x, Z=T)
    assert inverse.activation_energy()["activation_energy"] == pytest.approx(
        direct.activation_energy()["activation_energy"], rel=1e-5
    )


def test_power_exponential_activation_energy_is_arrhenius_at_constant_v():
    # With the non-thermal stress held constant its power is aliased and
    # the fit is the Arrhenius fit: the same activation energy and
    # intervals.
    x, T, arrhenius = _arrhenius_fit()
    Z = np.column_stack([T, np.full(T.size, 5.0)])
    with pytest.warns(UserWarning, match="cannot be estimated"):
        power_exp = surpyval.AcceleratedLife(
            surpyval.Weibull, surpyval.life_models.PowerExponential
        ).fit(x, Z=Z)
    # The likelihood-ratio interval is the same to the last digits (both
    # profile one likelihood). The Wald interval is not compared: each
    # model's comes from its own finite-difference Hessian, taken at the
    # point its search stopped (2e-8 apart), so its last digits are the
    # platform's (the lower bound 2.7e-7 relative apart on arm64 macOS,
    # 1.8e-6 on x86-64 Linux); its estimate is.
    for method, keys in (
        ("wald", ("activation_energy",)),
        ("lr", ("activation_energy", "lower", "upper")),
    ):
        expected = arrhenius.activation_energy(method=method)
        found = power_exp.activation_energy(method=method)
        assert found["parameter"] == "a"
        assert found["lower"] < found["activation_energy"] < found["upper"]
        for key in keys:
            assert found[key] == pytest.approx(expected[key], rel=1e-6)
    assert "Activation energy   : 0.6178 eV" in repr(power_exp)


def test_power_exponential_recovers_a_known_activation_energy():
    from surpyval.univariate.regression._accelerated_analysis import (
        BOLTZMANN_EV,
    )

    rng = np.random.default_rng(11)
    T = np.repeat([358.15, 378.15, 398.15], 30)
    V = np.tile(np.repeat([2.0, 4.0, 8.0], 10), 3)
    life = 1e-6 * np.exp(0.7 / 8.617333262e-5 / T) * V**-1.5
    x = life * rng.weibull(2.0, T.size)
    model = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.PowerExponential
    ).fit(x, Z=np.column_stack([T, V]))
    energy = model.activation_energy()
    a = model.params[model.parameter_names.index("a")]
    assert energy["activation_energy"] == a * BOLTZMANN_EV
    np.testing.assert_allclose(
        [energy["kelvin_lower"], energy["kelvin_upper"]],
        model.param_cb("a"),
    )
    assert energy["activation_energy"] == pytest.approx(0.7225, abs=1e-4)
    assert energy["lower"] < 0.7 < energy["upper"]
    lr = model.activation_energy(method="lr")
    assert lr["lower"] < 0.7 < lr["upper"]
    assert "Activation energy   : 0.7225 eV" in repr(model)


def test_common_shape_test_against_its_likelihoods_written_out():
    from scipy import optimize, stats

    x, T, model = _arrhenius_fit()
    test = model.common_shape_test()
    levels = np.unique(T)

    def neg_ll(log_alpha, beta, xs):
        alpha = np.exp(log_alpha)
        return -np.sum(stats.weibull_min.logpdf(xs, beta, scale=alpha))

    separate = 0.0
    for level in levels:
        xs = x[T == level]
        found = optimize.minimize(
            lambda q: neg_ll(q[0], np.exp(q[1]), xs),
            [np.log(xs.mean()), 0.5],
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 10000},
        )
        separate += found.fun

    def common(q):
        beta = np.exp(q[0])
        return sum(
            neg_ll(q[1 + j], beta, x[T == lv]) for j, lv in enumerate(levels)
        )

    start = [0.5] + [np.log(x[T == lv].mean()) for lv in levels]
    found = optimize.minimize(
        common,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 40000},
    )
    statistic = 2 * (found.fun - separate)
    assert test["statistic"] == pytest.approx(statistic, abs=1e-5)
    assert test["df"] == 2
    assert test["p_value"] == pytest.approx(stats.chi2.sf(statistic, 2), 1e-4)
    assert test["common_shape"] == pytest.approx(np.exp(found.x[0]), 1e-5)


def test_common_shape_test_leaves_out_a_level_with_one_failure():
    x, T, _ = _arrhenius_fit()
    c = np.zeros(T.size, int)
    low = np.flatnonzero(T == 358.15)
    c[low[1:]] = 1  # one failure at the lowest level
    x = np.where(c == 1, np.minimum(x, 1e12), x)
    model = surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.Arrhenius
    ).fit(x, Z=T, c=c)
    with pytest.warns(UserWarning, match=r"358.15: 1"):
        test = model.common_shape_test()
    assert test["df"] == 1 and test["left_out"] == {(358.15,): 1}
    ph = surpyval.WeibullPH.fit(x, T.reshape(-1, 1), c=c)
    with pytest.raises(ValueError, match="accelerated life model"):
        ph.common_shape_test()


def test_plot_life_stress_draws_the_life_its_bounds_and_the_levels():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, model = _arrhenius_fit()
    fig, ax = plt.subplots()
    out = model.plot_life_stress(p=0.1, stresses=[313.15], ax=ax)
    assert out is ax and ax.get_ylabel() == "B10 life"
    line = ax.get_lines()[0]
    grid, life = line.get_data()
    assert grid.min() == pytest.approx(313.15)
    np.testing.assert_allclose(
        life, model.qf(np.full(grid.size, 0.1), grid.reshape(-1, 1))
    )
    plt.close(fig)
    fig, ax = plt.subplots()
    model.plot_life_stress(p=None, ax=ax, points=False)
    assert ax.get_ylabel() == "Mean life"
    plt.close(fig)
    with pytest.raises(ValueError, match="column"):
        model.plot_life_stress(column=3)


def test_mean_cb_of_a_survival_that_levels_off_is_infinite():
    # A cured fraction: the survival never falls below it, the mean life
    # is infinite, and so are its bounds (as mean() says).
    rng = np.random.default_rng(7)
    Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
    cured = rng.uniform(size=200) < 0.3
    t = np.where(cured, np.inf, 5.0 * rng.weibull(1.5, 200))
    cens = rng.uniform(0, 20, 200)
    x, c = np.minimum(t, cens), (t > cens).astype(int)
    model = surpyval.MixtureCure(surpyval.Weibull).fit(x, Z, c=c)
    bounds = model.mean_cb([1.0])
    assert np.all(np.isinf(bounds))
    lr = model.mean_cb([1.0], method="lr")
    assert np.all(np.isinf(lr))
    assert np.isinf(model.mean_cb([1.0], method="lr", bound="lower"))


def _power_fit():
    np.random.seed(1)
    stress = np.repeat([20.0, 30.0, 40.0], 40)
    x = surpyval.Weibull.random(120, 10, 3) * (100.0 / stress)
    return surpyval.AcceleratedLife(
        surpyval.Weibull, surpyval.life_models.Power
    ).fit(x, Z=stress)


@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_mean_cb_lr_is_the_profile_likelihood_interval_of_the_mttf(alpha):
    # Reparameterise by the MTTF at stress 10, m = a 10^n Gamma(1 + 1/b),
    # profile the likelihood over (b, n) with Nelder-Mead, and solve
    # 2 (l_hat - l_profile(m)) = chi2_1(1 - alpha) on each side: the
    # interval the likelihood-ratio bound must give, found independently
    # of its searches.
    from scipy.optimize import brentq, minimize
    from scipy.special import gamma
    from scipy.stats import chi2

    model = _power_fit()
    p0 = np.asarray(model.params, float)

    def neg_ll(m, v):
        b, n = np.exp(v[0]), v[1]
        a = m / (10.0**n * gamma(1 + 1 / b))
        return float(model.model.neg_ll(model.data, 1.0, b, a, n))

    nll_hat = float(model.model.neg_ll(model.data, *p0))
    v0 = np.array([np.log(p0[1]), p0[3]])

    def deviance(m):
        found = minimize(
            lambda v: neg_ll(m, v),
            v0,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000},
        )
        return 2 * (found.fun - nll_hat) - chi2.ppf(1 - alpha, 1)

    m_hat = float(model.mean(10.0))
    expected = [
        brentq(deviance, 40.0, m_hat, xtol=1e-10),
        brentq(deviance, m_hat, 150.0, xtol=1e-10),
    ]
    # 95%: [58.1111, 94.4963]; 90%: [60.4305, 90.7442]
    lr = model.mean_cb(10.0, alpha_ci=alpha, method="lr")
    np.testing.assert_allclose(lr, expected, rtol=1e-6)
    wald = model.mean_cb(10.0, alpha_ci=alpha)
    np.testing.assert_allclose(lr, wald, rtol=0.02)
    # One side at alpha is an end of the two-sided interval at 2 alpha
    if alpha == 0.05:
        two = model.mean_cb(10.0, alpha_ci=0.1, method="lr")
        assert model.mean_cb(10.0, bound="lower", method="lr") == (
            pytest.approx(two[0], rel=1e-6)
        )
        assert model.mean_cb(10.0, bound="upper", method="lr") == (
            pytest.approx(two[1], rel=1e-6)
        )
        rows = model.mean_cb([10.0, 20.0], method="lr")
        assert rows.shape == (2, 2)
        np.testing.assert_allclose(rows[0], lr, rtol=1e-9)


def test_mean_cb_lr_of_an_exponential_is_t_over_its_hf_bound():
    # An Exponential's mean at a row is t / H(t | row) for every t, so the
    # likelihood-ratio bounds on the mean are t over those on Hf, ends
    # swapped: one region, two monotone maps of one function.
    np.random.seed(3)
    Z = np.random.binomial(1, 0.5, 80).reshape(-1, 1)
    x = surpyval.Exponential.random(80, 0.1) * np.exp(-0.5 * Z[:, 0])
    model = surpyval.ExponentialPH.fit(x, Z)
    lr = model.mean_cb([[0], [1]], method="lr")
    H = model.cb([5.0, 5.0], [[0], [1]], on="Hf", method="lr")
    np.testing.assert_allclose(lr, 5.0 / H[:, ::-1], rtol=1e-6)
    assert np.all(lr[:, 0] < model.mean([[0], [1]]))
    assert np.all(model.mean([[0], [1]]) < lr[:, 1])


def test_a_level_whose_own_law_runs_past_the_largest_number():
    # The default start fits the law at each stress alone. Between two ages,
    # the level at stress 1 is best described by a LogNormal with mu near
    # 896 (its density there is nearly a power of time): finite parameters,
    # verified, and a life of exp(896), which overflows. The fit then had no
    # start ("not finite at the initial parameter values"), although 0.35
    # fitted this sample, where the level's own search stopped at mu 151.
    rng = np.random.default_rng(0)
    s = np.repeat([1.0, 2.0, 3.0], 20)
    x = 30 / s * rng.weibull(2, 60)
    seen = (x > 2) & (x < 40)
    x, Z = x[seen], s[seen][:, None]
    level = surpyval.LogNormal.fit(x[Z[:, 0] == 1], tl=2.0, tr=40.0)
    assert level.params[0] > np.log(np.finfo(float).max)
    fitter = surpyval.AcceleratedLife(
        surpyval.LogNormal, surpyval.life_models.Power
    )
    model = fitter.fit(x, Z, tl=2.0, tr=40.0)
    assert model.maximum == "verified"
    # 0.35's estimates
    np.testing.assert_allclose(
        model.params, [1, 0.59798, 27.1847, -1.15426], rtol=1e-4
    )


@pytest.mark.parametrize("name", ["Weibull", "Gamma"])
def test_a_level_whose_own_shape_is_huge(name):
    # One failure just before the end of the coolest level, with 19 units
    # still running, is best described by a shape of 1819. The start had the
    # mean of the levels' shapes, and the fit was refused ("not finite at the
    # initial parameter values"); 0.35 had fitted such data.
    cool = [1784.7] + [1785.7] * 19
    warm = [259, 509, 833, 908, 1059, 1114, 1311, 1554, 2012, 2012]
    hot = [179, 228, 240, 340, 415, 443, 480, 510, 648, 648]
    hottest = [71, 87, 103, 171, 190, 194, 216, 257, 303, 303]
    x = np.array([*cool, *warm, *hot, *hottest])
    c = np.array([0] + [1] * 19 + 3 * ([0] * 9 + [1]))
    celsius = np.repeat([105.0, 125.0, 145.0, 165.0], [20, 10, 10, 10])
    kelvin = (celsius + 273.15)[:, None]
    dist = getattr(surpyval, name)
    assert surpyval.Weibull.fit(cool, c=c[:20]).beta > 1800
    # Each is an accelerated failure time model under another name
    for life, z in (
        (surpyval.life_models.Arrhenius, 1 / kelvin),
        (surpyval.life_models.Power, np.log(kelvin)),
    ):
        fitter = surpyval.AcceleratedLife(dist, life)
        model = no_warnings(fitter.fit, x, kelvin, c=c)
        same = surpyval.AFT(dist).fit(x, z, c=c)
        assert model.maximum == "verified"
        np.testing.assert_allclose(model.neg_ll(), same.neg_ll(), rtol=1e-10)
        # and from a start of one's own that is none
        with pytest.warns(UserWarning, match="default initial values"):
            far = fitter.fit(x, kelvin, c=c, init=model.params * 400)
        np.testing.assert_allclose(far.neg_ll(), same.neg_ll(), rtol=1e-10)
