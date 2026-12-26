"""Imperfect-repair models with covariates: ``ProportionalIntensityRenewal``
(Kijima I and II) and ``ProportionalIntensityARA``.

The checks are independent of the code under test: the likelihood written
out item by item from its definition, the models it reduces to (the plain
fitters, a proportional hazards regression of the gaps, a proportional
intensity Poisson process), finite differences, and simulation from known
parameters by a sampler written here. Seeds, sizes and tolerances were set
before the results were seen.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval
from surpyval import (
    Exponential,
    Gamma,
    LogLogistic,
    LogNormal,
    Weibull,
    WeibullPH,
)
from surpyval.recurrent import (
    ARA,
    CrowAMSAA,
    GeneralizedRenewal,
    ProportionalIntensityARA,
    ProportionalIntensityNHPP,
    ProportionalIntensityRenewal,
    RenewalRegressionModel,
)
from surpyval.recurrent.renewal._no_maximum import run_off
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.recurrent_utils import handle_xicn

RENEWAL = [
    pytest.param(ProportionalIntensityRenewal, {"kijima": "i"}, id="i"),
    pytest.param(ProportionalIntensityRenewal, {"kijima": "ii"}, id="ii"),
]
ARAS = [
    pytest.param(ProportionalIntensityARA, {"m": 1}, id="ara1"),
    pytest.param(ProportionalIntensityARA, {"m": 2}, id="ara2"),
    pytest.param(ProportionalIntensityARA, {"m": np.inf}, id="ara_inf"),
]
BOTH = [RENEWAL[0], RENEWAL[1], ARAS[1]]


def simulate(
    q, beta, items, seed, close=30.0, alpha=10.0, shape=2.0, kijima="i"
):
    """Histories to ``close`` of items with standard normal covariates,
    one gap at a time by inverting the Weibull's conditional survival."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta, dtype=float)
    x, Z, i, c = [], [], [], []
    for item in range(items):
        z = rng.normal(size=beta.size)
        ratio = np.exp(z @ beta)
        now = age = 0.0
        while True:
            energy = rng.exponential() / ratio
            gap = alpha * ((age / alpha) ** shape + energy) ** (1 / shape)
            gap -= age
            censored = now + gap > close
            now = close if censored else now + gap
            x.append(now)
            Z.append(z)
            i.append(item)
            c.append(int(censored))
            if censored:
                break
            age = age + q * gap if kijima == "i" else q * (age + gap)
    return np.array(x), np.array(Z), np.array(i), np.array(c)


@pytest.fixture(scope="module")
def histories():
    return simulate(0.4, [0.7, -0.3], 25, 11)


def quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def written_out(x, Z, i, c, restoration, alpha, shape, beta, ages):
    """The log-likelihood from its definition, item by item, for a Weibull
    life; ``ages(gaps, restoration)`` gives each gap's virtual age."""
    total = 0.0
    for item in np.unique(i):
        rows = i == item
        times, z = x[rows], Z[rows][0]
        gaps = np.diff(np.r_[0.0, times])
        ratio = np.exp(z @ beta)
        for gap, age, censored in zip(gaps, ages(gaps, restoration), c[rows]):
            end = age + gap
            total -= ratio * ((end / alpha) ** shape - (age / alpha) ** shape)
            if not censored:
                hazard = shape / alpha * (end / alpha) ** (shape - 1)
                total += np.log(ratio * hazard)
    return total


def kijima_i(gaps, q):
    return [q * sum(gaps[:k]) for k in range(len(gaps))]


def kijima_ii(gaps, q):
    ages = [0.0]
    for gap in gaps[:-1]:
        ages.append(q * (ages[-1] + gap))
    return ages


def ara(m):
    def ages(gaps, rho):
        times = np.cumsum(gaps)
        out = []
        for k in range(len(gaps)):
            t = 0.0 if k == 0 else times[k - 1]
            back = sum(
                (1 - rho) ** j * times[k - 1 - j]
                for j in range(int(min(m, k)))
            )
            out.append(t - rho * back)
        return out

    return ages


AGES = [
    pytest.param(
        ProportionalIntensityRenewal, {"kijima": "i"}, kijima_i, id="i"
    ),
    pytest.param(
        ProportionalIntensityRenewal, {"kijima": "ii"}, kijima_ii, id="ii"
    ),
    pytest.param(ProportionalIntensityARA, {"m": 1}, ara(1), id="ara1"),
    pytest.param(ProportionalIntensityARA, {"m": 3}, ara(3), id="ara3"),
    pytest.param(
        ProportionalIntensityARA, {"m": np.inf}, ara(np.inf), id="ara_inf"
    ),
]


# -- the likelihood ---------------------------------------------------------


@pytest.mark.parametrize("fitter, options, ages", AGES)
def test_likelihood_is_the_one_written_out(histories, fitter, options, ages):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    for theta in (
        model.params,
        np.array([0.3, 8.0, 1.5, 0.2, 0.5]),
        np.array([0.9, 14.0, 2.6, -0.4, 0.0]),
    ):
        expected = written_out(
            x, Z, i, c, theta[0], theta[1], theta[2], theta[3:], ages
        )
        assert -model._neg_ll(theta) == pytest.approx(expected, rel=1e-10)
    assert model.log_likelihood == pytest.approx(
        -model._neg_ll(model.params), rel=1e-12
    )


@pytest.mark.parametrize("fitter, options", [*RENEWAL, *ARAS])
@pytest.mark.parametrize(
    "dist, life",
    [
        (Weibull, [9.0, 1.8]),
        (LogNormal, [2.0, 0.6]),
        (Gamma, [2.0, 0.25]),
        (LogLogistic, [8.0, 2.2]),
    ],
    ids=lambda v: getattr(v, "name", ""),
)
def test_gradient_is_the_finite_difference(
    histories, fitter, options, dist, life
):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    data = model._neg_ll.args[0]
    neg_ll = fitter.create_negll_func(data, dist, data.Z, **options)
    theta = np.array([0.35, *life, 0.4, -0.2])
    value, grad = neg_ll.value_and_grad(theta)
    assert value == pytest.approx(neg_ll(theta), rel=1e-12)
    step = 1e-6
    central = [
        (neg_ll(theta + step * e) - neg_ll(theta - step * e)) / (2 * step)
        for e in np.eye(theta.size)
    ]
    np.testing.assert_allclose(grad, central, rtol=1e-5, atol=1e-5)


# -- what it reduces to -----------------------------------------------------


@pytest.mark.parametrize(
    "fitter, plain, options",
    [
        (ProportionalIntensityRenewal, GeneralizedRenewal, {"kijima": "i"}),
        (ProportionalIntensityRenewal, GeneralizedRenewal, {"kijima": "ii"}),
        (ProportionalIntensityARA, ARA, {"m": 2}),
    ],
    ids=["i", "ii", "ara2"],
)
@pytest.mark.parametrize("dist", [Weibull, LogNormal], ids=lambda d: d.name)
def test_covariates_all_zero_give_the_plain_fit(
    histories, fitter, plain, options, dist
):
    x, Z, i, c = histories
    base = plain.fit(x, i, c, dist=dist, **options)
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = fitter.fit(x, 0 * Z, i, c, dist=dist, **options)
    np.testing.assert_allclose(model.params[:3], base.params, rtol=1e-5)
    assert model.log_likelihood == pytest.approx(base.log_likelihood, abs=1e-8)
    assert np.isnan(model.coeffs).all()
    assert model.aliased.tolist() == [0, 1]


@pytest.mark.parametrize("fitter, options", [*RENEWAL, ARAS[0]])
def test_perfect_repair_is_proportional_hazards_of_the_gaps(
    histories, fitter, options
):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    first = np.r_[True, i[1:] != i[:-1]]
    gaps = np.where(first, x, x - np.r_[0.0, x[:-1]])
    ph = WeibullPH.fit(gaps, Z, c)
    perfect = model.repair_test().perfect
    assert perfect.log_likelihood == pytest.approx(-ph.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(perfect.params[1:], ph.params, rtol=1e-3)


@pytest.mark.parametrize("fitter, options", [*RENEWAL, *ARAS])
def test_minimal_repair_is_a_proportional_intensity_power_law(
    histories, fitter, options
):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    pi = ProportionalIntensityNHPP.fit(x, Z, i, c, baseline=CrowAMSAA)
    minimal = model.repair_test().minimal
    assert minimal.log_likelihood == pytest.approx(pi.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(minimal.params[3:], pi.coeffs, rtol=1e-3)


def test_ara_memory_one_and_infinity_are_the_kijima_types(histories):
    x, Z, i, c = histories
    for kijima, m in (("i", 1), ("ii", np.inf)):
        renewal = quiet_fit(
            ProportionalIntensityRenewal, x, Z, i, c, kijima=kijima
        )
        ara_fit = quiet_fit(ProportionalIntensityARA, x, Z, i, c, m=m)
        assert ara_fit.rho == pytest.approx(1 - renewal.q, abs=1e-4)
        np.testing.assert_allclose(
            ara_fit.params[1:], renewal.params[1:], rtol=1e-4
        )


# -- recovery ---------------------------------------------------------------


@pytest.mark.parametrize(
    "fitter, options, kijima, q",
    [
        (ProportionalIntensityRenewal, {"kijima": "i"}, "i", 0.4),
        (ProportionalIntensityRenewal, {"kijima": "ii"}, "ii", 0.6),
        (ProportionalIntensityARA, {"m": 1}, "i", 0.4),
    ],
    ids=["i", "ii", "ara1"],
)
def test_recovers_the_parameters_simulated_from(fitter, options, kijima, q):
    x, Z, i, c = simulate(q, [0.7, -0.3], 300, 2024, kijima=kijima)
    model = fitter.fit(x, Z, i, c, **options)
    assert model.maximum == "not proven"
    restoration = 1 - q if fitter is ProportionalIntensityARA else q
    truth = np.array([restoration, 10.0, 2.0, 0.7, -0.3])
    z = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(z) < 4)
    # (and the standard errors are small enough for that to mean much)
    assert np.all(model.standard_errors()[3:] < 0.06)


# -- the covariates ---------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_the_covariates_origin_moves_only_the_baseline(
    histories, fitter, options
):
    x, Z, i, c = histories
    near = quiet_fit(fitter, x, Z, i, c, **options)
    shift = np.array([20.0, -5.0])
    far = quiet_fit(fitter, x, Z + shift, i, c, **options)
    assert far.log_likelihood == pytest.approx(near.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(far.coeffs, near.coeffs, rtol=1e-4)
    assert far.restoration == pytest.approx(near.restoration, rel=1e-4)
    alpha, shape = near.model.params
    assert far.model.params[0] == pytest.approx(
        alpha * np.exp(shift @ near.coeffs / shape), rel=1e-3
    )
    np.testing.assert_allclose(
        far.standard_errors()[[0, 2, 3, 4]],
        near.standard_errors()[[0, 2, 3, 4]],
        rtol=2e-2,
    )


def test_the_covariates_units_scale_only_their_coefficients(histories):
    x, Z, i, c = histories
    near = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    units = np.array([1e4, 1e-4])
    far = quiet_fit(ProportionalIntensityRenewal, x, Z * units, i, c)
    np.testing.assert_allclose(far.coeffs * units, near.coeffs, rtol=1e-4)
    np.testing.assert_allclose(
        far.standard_errors()[3:] * units,
        near.standard_errors()[3:],
        rtol=2e-2,
    )


def test_a_baseline_that_cannot_reach_z_0_is_refused(histories):
    x, Z, i, c = histories
    with pytest.raises(ValueError, match="nearer 0"):
        quiet_fit(ProportionalIntensityRenewal, x, Z + 1e5, i, c)


def test_collinear_and_constant_columns_are_aliased(histories):
    x, Z, i, c = histories
    ones = np.ones(len(x))
    wide = np.column_stack([Z[:, 0], ones, Z[:, 1], Z[:, 0] - Z[:, 1]])
    kept = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    with pytest.warns(UserWarning):
        model = ProportionalIntensityRenewal.fit(x, wide, i, c)
    assert model.aliased.tolist() == [1, 3]
    np.testing.assert_allclose(model.coeffs[[0, 2]], kept.coeffs, rtol=1e-5)
    assert model.log_likelihood == pytest.approx(kept.log_likelihood, abs=1e-8)
    assert model.aic() == pytest.approx(kept.aic(), abs=1e-8)
    cov = model.covariance()
    assert np.isnan(cov[[4, 6]]).all() and np.isnan(cov[:, [4, 6]]).all()
    keep = [0, 1, 2, 3, 5]
    np.testing.assert_allclose(
        cov[np.ix_(keep, keep)], kept.covariance(), rtol=1e-2, atol=1e-6
    )
    for method in ("wald", "lr"):
        with pytest.warns(UserWarning):
            assert np.isnan(model.param_cb("coef_1", method=method)).all()
        np.testing.assert_allclose(
            model.param_cb("coef_0", method=method),
            kept.param_cb("coef_0", method=method),
            rtol=1e-2,
        )
    assert np.isnan(model.repair_test().perfect.params[[4, 6]]).all()


def test_a_constant_column_is_estimated_where_the_life_has_no_scale(
    histories,
):
    """A LogNormal's hazard times a constant is not a LogNormal's, so a
    constant covariate has an estimate of its own."""
    x, _, i, c = histories
    model = quiet_fit(
        ProportionalIntensityRenewal,
        x,
        np.ones(len(x)),
        i,
        c,
        dist=LogNormal,
    )
    assert model.aliased.size == 0
    assert np.isfinite(model.coeffs).all()


def test_covariates_that_change_within_an_item_are_refused(histories):
    x, Z, i, c = histories
    moving = Z.copy()
    moving[np.flatnonzero(i == 3)[0], 1] += 1.0
    for fitter in (ProportionalIntensityRenewal, ProportionalIntensityARA):
        with pytest.raises(ValueError, match="3"):
            fitter.fit(x, moving, i, c)


def test_missing_covariates_are_refused(histories):
    x, Z, i, c = histories
    missing = Z.copy()
    missing[0, 0] = np.nan
    with pytest.raises(ValueError):
        ProportionalIntensityRenewal.fit(x, missing, i, c)


# -- the data ---------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_fit_from_df_names_the_coefficients(histories, fitter, options):
    x, Z, i, c = histories
    df = pd.DataFrame(
        {"t": x, "id": i, "c": c, "load": Z[:, 0], "temp": Z[:, 1]}
    )
    model = fitter.fit_from_df(
        df,
        x_col="t",
        Z_cols=["load", "temp"],
        i_col="id",
        c_col="c",
        **options,
    )
    base = quiet_fit(fitter, x, Z, i, c, **options)
    np.testing.assert_allclose(model.params, base.params, rtol=1e-9)
    assert model.parameter_names[3:] == ["load", "temp"]
    assert "load" in repr(model)
    again = surpyval.from_dict(model.to_dict())
    assert again.parameter_names == model.parameter_names


@pytest.mark.parametrize("fitter, options", BOTH)
def test_delayed_entry_is_as_new_at_entry(histories, fitter, options):
    x, Z, i, c = histories
    entry = np.where(i % 2 == 0, 7.0, 0.0)
    base = quiet_fit(fitter, x, Z, i, c, **options)
    late = quiet_fit(fitter, x + entry, Z, i, c, tl=entry, **options)
    np.testing.assert_allclose(late.params, base.params, rtol=1e-6)


@pytest.mark.parametrize("fitter, options, ages", AGES[:4])
def test_items_without_events_count_their_exposure(
    histories, fitter, options, ages
):
    x, Z, i, c = histories
    x = np.r_[x, 25.0, 30.0]
    Z = np.r_[Z, [[-1.0, 0.5], [-2.0, 0.0]]]
    i = np.r_[i, 98, 99]
    c = np.r_[c, 1, 1]
    model = quiet_fit(fitter, x, Z, i, c, **options)
    theta = model.params
    assert model.log_likelihood == pytest.approx(
        written_out(x, Z, i, c, theta[0], *theta[1:3], theta[3:], ages),
        rel=1e-10,
    )


def test_a_group_without_events_has_no_finite_coefficient(histories):
    """The likelihood rises for ever as that group's intensity goes to 0:
    refused, and fitted where asked to be, as a bootstrap asks."""
    x, Z, i, c = histories
    group = np.zeros(len(x))
    x = np.r_[x, 30.0, 30.0, 30.0]
    i = np.r_[i, 97, 98, 99]
    c = np.r_[c, 1, 1, 1]
    group = np.r_[group, 1.0, 1.0, 1.0]
    with pytest.raises(NoFiniteMaximumError, match="coef_0.*Merge the group"):
        ProportionalIntensityRenewal.fit(x, group, i, c)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = ProportionalIntensityRenewal.fit(x, group, i, c)
    assert model.maximum == "no finite maximum"
    assert model.coeffs[0] < -5
    # ... and the other parameters are those of the items with failures
    others = quiet_fit(GeneralizedRenewal, x[:-3], i[:-3], c[:-3])
    np.testing.assert_allclose(model.params[:3], others.params, rtol=1e-2)


def test_separation_is_found_in_any_direction_and_only_there():
    c = np.array([0, 0, 1, 1])
    Z = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]])

    def moved(scaled):
        data = handle_xicn([1, 2, 3, 4], [1, 2, 3, 4], c, Z=Z)
        found = run_off(
            data,
            LogNormal,
            np.arange(2),
            ["a", "b"],
            scaled,
            "ARA",
            "rho",
        )
        return None if found is None else found.moved

    # x + y is 1 at both failures, 2 and 1 at the others: its opposite
    # falls at row 2 alone
    assert moved(True) == ["a", "b"]
    # (from 0 itself, x + y is not 0 at the failures)
    assert moved(False) is None
    # A row either side of the failures' line: neither sign works
    Z[3] = 0.0
    assert moved(True) is None


@pytest.mark.parametrize("fitter, options", BOTH)
def test_data_the_plain_models_refuse(histories, fitter, options):
    x, Z, i, c = histories
    left = c.copy()
    left[0] = -1
    with pytest.raises(ValueError, match="right.censored"):
        fitter.fit(x, Z, i, left, **options)
    with pytest.raises(ValueError, match="init"):
        fitter.fit(x, Z, i, c, init=[0.5, 10.0, 2.0], **options)


def test_an_exponential_life_names_the_model_to_use(histories):
    x, Z, i, c = histories
    with pytest.warns(UserWarning, match="ProportionalIntensityHPP"):
        ProportionalIntensityRenewal.fit(x, Z, i, c, dist=Exponential)


def test_init_is_used_and_checked(histories):
    x, Z, i, c = histories
    base = quiet_fit(ProportionalIntensityRenewal, x, Z + 3, i, c)
    model = quiet_fit(
        ProportionalIntensityRenewal, x, Z + 3, i, c, init=base.params
    )
    np.testing.assert_allclose(model.params, base.params, rtol=1e-4)


# -- estimates on the edge of the range -------------------------------------


@pytest.fixture(scope="module")
def renewed():
    """Gaps that lengthen with each failure, the opposite of ageing
    between repairs: the estimate of q is on the edge, 0."""
    gaps = np.array([3.0, 6.0, 9.0, 13.0, 16.0, 8.0])
    x, Z, i, c = [], [], [], []
    for item, (z, stretch) in enumerate(
        [(0.0, 1.0), (1.0, 0.7), (0.5, 0.9), (0.2, 0.8), (0.9, 1.1)]
    ):
        x.append(np.cumsum(gaps * stretch))
        Z.append(np.full(6, z))
        i.append(np.full(6, item))
        c.append(np.array([0, 0, 0, 0, 0, 1]))
    return tuple(np.concatenate(v) for v in (x, Z, i, c))


@pytest.mark.parametrize(
    "fitter, edge",
    [(ProportionalIntensityRenewal, 0.0), (ProportionalIntensityARA, 1.0)],
    ids=["q", "rho"],
)
def test_an_estimate_on_the_edge(renewed, fitter, edge):
    x, Z, i, c = renewed
    model = quiet_fit(fitter, x, Z, i, c)
    first = np.r_[True, i[1:] != i[:-1]]
    gaps = np.where(first, x, x - np.r_[0.0, x[:-1]])
    ph = WeibullPH.fit(gaps, Z, c)
    assert model.log_likelihood >= -ph.neg_ll() - 1e-6
    assert model.restoration == pytest.approx(edge, abs=1e-6)
    np.testing.assert_allclose(model.params[1:], ph.params, rtol=1e-3)
    cov = model.covariance()
    assert np.isnan(cov[0]).all() and np.isnan(cov[:, 0]).all()
    # the others' are the proportional hazards fit's
    np.testing.assert_allclose(cov[1:, 1:], ph.covariance(), rtol=2e-2)
    table = model.summary()
    assert np.isnan(table["se"].iloc[0])
    low, high = model.param_cb(model.parameter_names[0], method="lr")
    assert (low if edge == 0 else high) == pytest.approx(edge, abs=1e-6)
    assert "edge of its range" in repr(model)
    assert model.repair_test().perfect.p_value == 1.0


# -- bounds -----------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_lr_bounds_are_where_the_profile_falls(histories, fitter, options):
    from scipy.stats import chi2

    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    drop = chi2.ppf(0.95, 1) / 2
    for end in model.param_cb("coef_0", method="lr"):
        # The profile at the end, by a search of its own
        from scipy.optimize import minimize

        def held(p):
            theta = np.r_[p[0], np.exp(p[1:3]), end, p[3]]
            low = 0.0
            high = 1.0 if "m" in options else np.inf
            if not low <= theta[0] <= high:
                return 1e10
            value = model._neg_ll(theta)
            return value if np.isfinite(value) else 1e10

        at = model.params
        start = np.r_[at[0], np.log(at[1:3]), at[4]]
        res = minimize(
            held,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-9, "maxiter": 5000},
        )
        assert model.log_likelihood + res.fun == pytest.approx(drop, abs=2e-3)
    low, high = model.param_cb(model.parameter_names[0], method="lr")
    for end in (low, high):
        assert model.log_likelihood - model._profile_ll(
            float(end)
        ) == pytest.approx(drop, abs=2e-3)


def test_every_bound_of_a_coefficient_agrees_roughly(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    wald = model.param_cb("coef_0")
    for method in ("lr", "bootstrap", "bca", "parametric_bootstrap"):
        options = {} if method == "lr" else {"n_boot": 60, "random_state": 1}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cb = model.param_cb("coef_0", method=method, **options)
        assert cb[0] < model.coeffs[0] < cb[1]
        assert 0.4 < (cb[1] - cb[0]) / (wald[1] - wald[0]) < 2.5


# -- prediction and simulation ----------------------------------------------


@pytest.mark.parametrize("dist", [Weibull, LogNormal], ids=lambda d: d.name)
@pytest.mark.parametrize(
    "fitter, option",
    [
        (ProportionalIntensityRenewal, "i"),
        (ProportionalIntensityRenewal, "ii"),
        (ProportionalIntensityARA, 2),
    ],
    ids=["i", "ii", "ara2"],
)
def test_simulated_gaps_have_the_models_cumulative_hazard(
    fitter, option, dist
):
    """Each simulated gap's conditional cumulative hazard is Exp(1):
    the residuals of the simulated histories, from the likelihood's side
    of the code, against the simulation's."""
    from scipy.stats import kstest

    life = [10.0, 2.0] if dist is Weibull else [2.0, 0.5]
    model = fitter.from_params(life, [0.8, -0.4], 0.5, option, dist)
    z = np.array([1.0, 0.5])
    data = model.count_terminated_simulation_data(
        5, z, items=200, random_state=3
    )
    x = np.asarray(data.x)
    i = np.asarray(data.i)
    Z = np.broadcast_to(z, (x.size, 2))
    from surpyval.utils.recurrent_utils import handle_xicn

    prepared = handle_xicn(
        x, i, np.asarray(data.c), Z=Z, as_recurrent_data=True
    )
    residuals = fitter._rescaled_increments(model, prepared)
    assert residuals.mean() == pytest.approx(1.0, abs=0.1)
    assert kstest(residuals, "expon").pvalue > 1e-3


def test_mcf_matches_the_poisson_process_at_minimal_repair():
    model = ProportionalIntensityRenewal.from_params([10.0, 2.0], [0.7], 1.0)
    t = np.array([5.0, 10.0, 20.0])
    expected = np.exp(0.7 * 0.5) * (t / 10.0) ** 2
    items = 4000
    got = model.mcf(t, [0.5], items=items, random_state=7)
    assert np.all(np.abs(got - expected) < 5 * np.sqrt(expected / items))


def test_mcf_pairs_times_with_covariate_rows():
    model = ProportionalIntensityARA.from_params([10.0, 2.0], [0.7], 0.5)
    t = np.array([5.0, 10.0, 15.0, 20.0])
    Z = np.array([[1.0], [0.0], [1.0], [0.0]])
    whole = [model.mcf(t, [z], items=100, random_state=4) for z in (1.0, 0.0)]
    expected = [whole[0][0], whole[1][1], whole[0][2], whole[1][3]]
    np.testing.assert_array_equal(
        model.mcf(t, Z, items=100, random_state=4), expected
    )
    several = model.mcf(10.0, Z, items=100, random_state=4)
    assert several.shape == (4,) and several[0] == several[2] > several[1]
    with pytest.raises(ValueError):
        model.mcf(t, Z[:3])


def test_next_failure_uses_the_units_covariates(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    alpha, shape = model.model.params
    states = model.states()
    ages = []
    ratios = []
    for item in np.unique(i):
        gaps = np.diff(np.r_[0.0, x[i == item]])
        ages.append(kijima_i(gaps, model.q)[-1] + gaps[-1])
        ratios.append(np.exp(Z[i == item][0] @ model.coeffs))
    ages, ratios = np.array(ages), np.array(ratios)
    H = ratios * (((ages + 4) / alpha) ** shape - (ages / alpha) ** shape)
    np.testing.assert_allclose(model.next_failure_sf(4.0), np.exp(-H))
    np.testing.assert_allclose(
        model.next_failure_hf(4.0),
        ratios * shape / alpha * ((ages + 4) / alpha) ** (shape - 1),
    )
    median = model.next_failure_qf(0.5)
    np.testing.assert_allclose(
        np.diag(model.next_failure_sf(median)), 0.5, rtol=1e-8
    )
    after = model.advance(states, 4.0)
    np.testing.assert_allclose(after.intensity_ratio, ratios)


def test_units_not_in_the_data_need_their_covariates(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    with pytest.raises(ValueError, match="Z"):
        model.next_failure_sf(4.0, age=[1.0, 2.0])
    with pytest.raises(ValueError, match="Z"):
        model.states([1.0, 2.0])
    with pytest.raises(ValueError, match="Z"):
        model.states([1.0, 2.0], Z=[[0.0, 1.0, 2.0]])
    units = model.states([1.0, 2.0], Z=[[0.0, 1.0], [1.0, 0.0]])
    assert model.next_failure_sf(4.0, states=units).shape == (2,)


def test_forecast_takes_the_covariates(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    own = surpyval.forecast(model, horizon=5.0, items=50, random_state=1)
    np.testing.assert_allclose(
        own.probability[:, 0], 1 - model.next_failure_sf(5.0)
    )
    new = surpyval.forecast(
        model,
        age=[0.0, 0.0],
        horizon=5.0,
        Z=[[0.0, 0.0], [2.0, 0.0]],
        items=400,
        random_state=1,
    )
    assert new.probability[1, 0] > new.probability[0, 0]
    assert new.unit_expected[1, 0] > new.unit_expected[0, 0]


# -- the model --------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_serialises(histories, fitter, options):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, unit="hours", **options)
    again = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    assert isinstance(again, RenewalRegressionModel)
    np.testing.assert_array_equal(again.params, model.params)
    np.testing.assert_allclose(again.covariance(), model.covariance())
    assert again.unit == "hours"
    np.testing.assert_array_equal(
        again.mcf([5, 20], [1, 0], items=50, random_state=0),
        model.mcf([5, 20], [1, 0], items=50, random_state=0),
    )
    np.testing.assert_allclose(
        again.param_cb("coef_1"), model.param_cb("coef_1")
    )
    pickled = pickle.loads(pickle.dumps(model))
    assert pickled.log_likelihood == model.log_likelihood
    with pytest.raises(ValueError):
        again.param_cb("coef_1", method="lr")


def test_with_params(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityARA, x, Z, i, c, m=2)
    other = model.with_params([0.5, 9.0, 2.0, 0.1, 0.2])
    assert other.m == 2
    np.testing.assert_array_equal(other.params, [0.5, 9.0, 2.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        model.with_params([1.5, 9.0, 2.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        model.with_params([0.5, 9.0, 2.0])


def test_from_params_checks():
    for fitter in (ProportionalIntensityRenewal, ProportionalIntensityARA):
        with pytest.raises(ValueError):
            fitter.from_params([10.0, 2.0], [0.7], -0.5)
        with pytest.raises(ValueError, match="coeffs"):
            fitter.from_params([10.0, 2.0], [], 0.5)
    with pytest.raises(ValueError):
        ProportionalIntensityRenewal.from_params(
            [10.0, 2.0], [0.7], 0.5, kijima="iii"
        )
    model = ProportionalIntensityRenewal.from_params([10.0, 2.0], [0.7], 0.5)
    assert "coef_0" in repr(model)
    with pytest.raises(ValueError):
        model.mcf([1.0], [[1.0, 2.0]])


def test_diagnostics(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityRenewal, x, Z, i, c)
    # A maximum over the baseline's scale: the cumulative hazard over
    # every gap, censored ones too, sums to the events
    data = model._neg_ll.args[0]
    increments = (
        type(model)._regression_fitter(model)._rescaled_increments(model, data)
    )
    assert increments.sum() == pytest.approx((c == 0).sum(), rel=1e-4)
    np.testing.assert_allclose(model.residuals(), increments[c == 0])
    test = model.cramer_von_mises(n_boot=20, random_state=1)
    assert 0 < test.p_value <= 1
    report = model.diagnose(n_boot=20, random_state=1)
    assert "fit" in str(report)
    ax = model.plot(items=20, random_state=1)
    assert ax is not None
