import warnings

import autograd
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import surpyval as sp  # noqa: E402
from surpyval.recurrent import (  # noqa: E402
    ARA,
    ARI,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
    GoelOkumoto,
    MusaOkumoto,
)
from surpyval.recurrent.renewal.ari import ari_reduction  # noqa: E402
from surpyval.tests._helpers import (  # noqa: E402
    REPAIR_FLEET_C,
    REPAIR_FLEET_I,
    REPAIR_FLEET_X,
)
from surpyval.utils.model_data import as_event_history  # noqa: E402
from surpyval.utils.no_maximum import PASSED_CHECKS  # noqa: E402
from surpyval.utils.recurrent_utils import handle_xicn  # noqa: E402

X = np.array([3, 9, 20, 35, 56, 4, 11, 25, 44, 70], dtype=float)
I = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])


def test_ari_reduction_helper():
    lams = [0.2, 0.5, 0.9]
    rho = 0.4
    # m = 1 keeps only the most recent failure intensity.
    assert np.isclose(ari_reduction(lams, rho, 1), rho * 0.9)
    # m = 2 keeps the last two.
    assert np.isclose(
        ari_reduction(lams, rho, 2), rho * (0.9 + (1 - rho) * 0.5)
    )
    # m = inf keeps the whole memory-weighted history.
    assert np.isclose(
        ari_reduction(lams, rho, np.inf),
        rho * (0.9 + (1 - rho) * 0.5 + (1 - rho) ** 2 * 0.2),
    )
    assert ari_reduction([], rho, 1) == 0.0


@pytest.mark.parametrize("dist", [CrowAMSAA, Duane])
def test_ari_rho_zero_matches_nhpp(dist):
    # With rho = 0 there is no intensity reduction, so the ARI log-likelihood
    # must equal the plain NHPP log-likelihood of the baseline intensity.
    data = handle_xicn(X, I, as_recurrent_data=True)
    ari_negll = ARI.create_negll_func(data, dist, m=1)
    nhpp_negll = dist.create_negll_func(data)
    for params in ([100.0, 1.3], [50.0, 1.4]):
        a = ari_negll([0.0, *params])
        b = nhpp_negll(params)
        assert np.isfinite(a) and np.isclose(a, b)


def test_ari_fit_and_information_criteria():
    model = ARI.fit(X, I, m=1, baseline=CrowAMSAA)
    assert 0.0 <= model.rho <= 1.0
    k = model._mle.size
    n = model._n_obs
    ll = model.log_likelihood
    assert np.isclose(ll, -model.res.fun)
    assert np.isclose(model.aic(), 2 * k - 2 * ll)
    assert np.isclose(model.bic(), k * np.log(n) - 2 * ll)
    assert model.parameter_names == ["rho", "alpha", "beta"]
    assert "ARI" in repr(model)


def test_ari_mcf_simulation_monotonic():
    model = ARI.from_params([60.0, 2.0], rho=0.3, m=1, baseline=CrowAMSAA)
    mcf = model.mcf(
        np.array([5.0, 10.0, 20.0, 30.0]), items=800, random_state=0
    )
    assert np.all(np.diff(mcf) >= -1e-9)
    assert np.all(mcf >= 0)


def test_ari_validates_memory():
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            ARI.fit(X, I, m=bad)


def test_ari_rejects_unsupported_censoring():
    c = np.zeros_like(I)
    c[-1] = 2  # interval censoring not supported
    with pytest.raises(ValueError, match="censoring code"):
        ARI.fit(X, I, c=c, m=1)


def test_ari_inference_requires_fit_from_data():
    model = ARI.from_params([60.0, 2.0], rho=0.3, m=1, baseline=CrowAMSAA)
    with pytest.raises(ValueError, match="fitted from data"):
        model.aic()


# -- the vectorised likelihood against the scalar original -------------
#
# The likelihood used to walk every event in Python, calling the
# baseline cif/iif and rebuilding the reduction from the failure history
# each step. That was ~10ms per event and made a 250-item fit take 19
# seconds. The replacement evaluates the whole sample at once, summing
# over the reduction *window offset* instead of over the events. The
# original is kept here as the oracle so the two cannot drift apart.


def _scalar_negll(data, dist, m, params):
    """The original per-event implementation, verbatim."""
    _, idx = np.unique(data.i, return_index=True)
    x_by_item = np.split(data.x, idx)[1:]
    c_by_item = np.split(data.c, idx)[1:]

    rho = params[0]
    dist_params = params[1:]

    ll = 0.0
    for x_item, c_item in zip(x_by_item, c_by_item):
        prev = 0.0
        reduction = 0.0
        history_iif = []
        for t, censor in zip(x_item, c_item):
            delta_cif = dist.cif(t, *dist_params) - dist.cif(
                prev, *dist_params
            )
            ll -= delta_cif - reduction * (t - prev)
            if censor == 0:
                intensity = dist.iif(t, *dist_params) - reduction
                if intensity <= 0:
                    return np.inf
                ll += np.log(intensity)
                history_iif.append(dist.iif(t, *dist_params))
                reduction = ari_reduction(history_iif, rho, m)
            prev = t
    return -ll


PARAM_GRID = [
    [0.0, 20.0, 1.5],
    [0.1, 20.0, 1.5],
    [0.5, 20.0, 1.5],
    [0.9, 20.0, 1.5],
    [0.999, 20.0, 1.5],
    [0.5, 5.0, 0.7],
    [0.3, 50.0, 2.5],
]


@pytest.mark.parametrize("m", [1, 2, 3, np.inf])
def test_vectorised_negll_matches_the_scalar_original(m):
    truth = ARI.from_params([20.0, 1.5], 0.5, m=m, baseline=CrowAMSAA)
    data = truth.count_terminated_simulation_data(6, items=12, random_state=1)
    negll = ARI.create_negll_func(data, CrowAMSAA, m)
    for params in PARAM_GRID:
        want = _scalar_negll(data, CrowAMSAA, m, np.array(params))
        got = negll(np.array(params))
        if np.isinf(want):
            assert np.isinf(got) and np.sign(want) == np.sign(got)
        else:
            assert got == pytest.approx(want, rel=1e-12)


def test_vectorised_negll_matches_with_censoring_and_uneven_items():
    # Items of different lengths, some ending in a suspension, is where
    # the per-item bookkeeping has to be right: a reduction must not leak
    # from one item into the next, and a suspension consumes an interval
    # without updating the reduction.
    x = np.array([3, 9, 20, 35, 4, 11, 7, 15, 22, 40], dtype=float)
    i = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3, 3])
    c = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 1])
    data = handle_xicn(x, i, c)
    for m in (1, 2, np.inf):
        negll = ARI.create_negll_func(data, CrowAMSAA, m)
        for params in PARAM_GRID:
            want = _scalar_negll(data, CrowAMSAA, m, np.array(params))
            got = negll(np.array(params))
            if np.isinf(want):
                assert np.isinf(got)
            else:
                assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize(
    "params",
    [
        [0.9, 20.0, 0.7],  # decreasing baseline: the reduction overtakes it
        [1.0, 20.0, 1.0],  # flat baseline, full reduction: intensity is 0
    ],
    ids=["overtaken", "exactly zero"],
)
def test_negll_is_infinite_when_the_intensity_is_not_positive(params):
    # A non-positive reduced intensity is outside the model's support.
    # The scalar loop returned early on it; the vectorised form has to
    # test before taking logs rather than warning its way to a nan. Note
    # a rising baseline (beta > 1) stays positive even at rho = 1, so
    # the case has to be built from a flat or falling one.
    truth = ARI.from_params([20.0, 1.5], 0.5, m=1, baseline=CrowAMSAA)
    data = truth.count_terminated_simulation_data(6, items=10, random_state=2)
    negll = ARI.create_negll_func(data, CrowAMSAA, 1)
    got = negll(np.array(params))
    assert np.isinf(got) and got > 0
    # ... and the original agrees it is out of support.
    assert np.isinf(_scalar_negll(data, CrowAMSAA, 1, np.array(params)))


def test_fit_scales_to_many_items():
    # 250 items took 19 seconds under the per-event loop.
    truth = ARI.from_params([20.0, 1.5], 0.5, m=1, baseline=CrowAMSAA)
    data = as_event_history(
        truth.count_terminated_simulation_data(8, items=250, random_state=5)
    )
    model = ARI._fit_from_recurrent_data(data, baseline=CrowAMSAA, m=1)
    assert 0.0 <= model.rho <= 1.0
    assert np.isfinite(model.model.params).all()


# -- #495: ARI's dist is an intensity model, ARA's a lifetime distribution --


@pytest.mark.parametrize(
    "dist", [sp.Weibull, sp.Exponential, sp.LogNormal, sp.Gamma]
)
def test_ari_refuses_a_lifetime_distribution_clearly(dist):
    # It failed with AttributeError: 'Weibull_' object has no attribute
    # 'parameter_initialiser', from inside the fit.
    with pytest.raises(ValueError, match="baseline intensity model") as err:
        ARI.fit(X, I, baseline=dist)
    message = str(err.value)
    assert "CrowAMSAA" in message and "ARA" in message
    with pytest.raises(ValueError, match="baseline intensity model"):
        ARI._fit_from_recurrent_data(handle_xicn(X, I), baseline=dist)
    with pytest.raises(ValueError, match="baseline intensity model"):
        ARI.from_params([10.0, 2.0], 0.5, baseline=dist)


def test_ari_refuses_anything_else_clearly():
    with pytest.raises(ValueError, match="must be a recurrence intensity"):
        ARI.fit(X, I, baseline="CrowAMSAA")


@pytest.mark.parametrize("fitter", [ARA, GeneralizedRenewal])
def test_lifetime_fitters_refuse_an_intensity_model_clearly(fitter):
    # ARA.fit(x, i, dist=CrowAMSAA) said "Item 0.0 has more than one
    # right censored time".
    with pytest.raises(ValueError, match="not an intensity model.*ARI"):
        fitter.fit(X, I, dist=CrowAMSAA)
    with pytest.raises(ValueError, match="not an intensity model"):
        fitter.from_params([10.0, 2.0], 0.5, dist=CrowAMSAA)


def test_g1_refuses_an_intensity_model_clearly():
    with pytest.raises(ValueError, match="not an intensity model"):
        GeneralizedOneRenewal.fit(X, I, dist=Duane)
    with pytest.raises(ValueError, match="not an intensity model"):
        GeneralizedOneRenewal.from_params([10.0, 2.0], 0.5, dist=Duane)


@pytest.mark.parametrize("dist", [CrowAMSAA, Duane, CoxLewis])
def test_ari_still_takes_every_intensity_model(dist):
    model = ARI.fit(X, I, baseline=dist)
    assert model.model.dist is dist
    assert 0.0 <= model.rho <= 1.0


# -- #507: ARI's baseline intensity is `baseline=`, not `dist=` --------------


@pytest.mark.parametrize(
    "method", ["fit", "_fit_from_recurrent_data", "fit_from_df"]
)
def test_ari_takes_its_baseline_as_baseline(method):
    # In ARA, GeneralizedRenewal and GeneralizedOneRenewal `dist` is a
    # lifetime distribution; in ARI it was the baseline intensity model,
    # so `dist=sp.Weibull` was a natural mistake. `dist=`, deprecated in
    # v0.22, is removed in v0.23: an unknown argument.
    import pandas as pd

    def call(**kw):
        if method == "fit":
            return ARI.fit(X, I, m=1, **kw)
        if method == "_fit_from_recurrent_data":
            return ARI._fit_from_recurrent_data(handle_xicn(X, I), m=1, **kw)
        df = pd.DataFrame({"x": X, "i": I})
        return ARI.fit_from_df(df, x_col="x", i_col="i", m=1, **kw)

    new = call(baseline=Duane)
    assert new.model.dist is Duane
    with pytest.raises(TypeError, match="unexpected keyword argument 'dist'"):
        call(dist=Duane)


def test_ari_from_params_takes_baseline():
    new = ARI.from_params(baseline_params=[20.0, 1.5], rho=0.5, baseline=Duane)
    assert new.model.dist is Duane
    with pytest.raises(TypeError, match="unexpected keyword argument 'dist'"):
        ARI.from_params([20.0, 1.5], 0.5, dist=Duane)
    with pytest.raises(
        TypeError, match="unexpected keyword argument 'dist_params'"
    ):
        ARI.from_params(dist_params=[20.0, 1.5], rho=0.5, baseline=Duane)


def test_ari_signatures_name_the_baseline():
    import inspect

    for method in ("fit", "_fit_from_recurrent_data", "from_params"):
        params = inspect.signature(getattr(ARI, method)).parameters
        assert "baseline" in params and "dist" not in params, method
        assert params["baseline"].default is CrowAMSAA


def test_ari_lifetime_distribution_error_names_baseline():
    with pytest.raises(ValueError, match="`baseline` is the baseline"):
        ARI.fit(X, I, baseline=sp.Weibull)


def test_ari_saved_before_the_rename_still_loads():
    # The layout written before #507 (and still written): the baseline's
    # name under "dist".
    from surpyval.recurrent.renewal.renewal_model import RenewalModel

    saved = {
        "model": "RenewalModel",
        "family": "ARI",
        "dist": "Duane",
        "params": [20.0, 1.5],
        "restoration": 0.5,
        "how": "from_params",
        "m": 1,
        "schema": 1,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        model = RenewalModel.from_dict(dict(saved))
        # Saved again, it gains only the (empty) covariance entry.
        assert model.to_dict() == {**saved, "covariance": None}
    assert model.model.dist is Duane
    np.testing.assert_array_equal(model.params, [0.5, 20.0, 1.5])


# ---------------------------------------------------------------------------
# Infeasible starts.
# ---------------------------------------------------------------------------


def test_ari_fit_skips_infeasible_start_without_warnings():
    # The rho = 0.9 start drives the intensity negative (zero likelihood);
    # Nelder-Mead from it used to warn about inf - inf.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ARI.fit(REPAIR_FLEET_X, REPAIR_FLEET_I, REPAIR_FLEET_C, m=1)
    # (its maximum is on the edge, rho = 1: maximal repair)
    assert 0 < model.rho <= 1


def test_infeasible_user_init_is_reported():
    with pytest.raises(ValueError, match="zero likelihood"):
        ARI.fit(
            REPAIR_FLEET_X,
            REPAIR_FLEET_I,
            REPAIR_FLEET_C,
            m=1,
            init=[0.9, 7.8, 0.74],
        )


def test_ari_refuses_a_baseline_that_can_rise_again():
    """On a clock an intensity can fall and rise again, waking a unit whose
    intensity had reached 0. The expected count by 100 of the first model
    is 1.380 (a simulation of max(lambda_0 - R, 0) on a fine grid); the
    package's simulation gave 1.33, or 1.00 in another unit of time."""
    from surpyval.recurrent import HPP, ChangePoint, EffortClock

    change = ChangePoint(CrowAMSAA, tau=30.0)
    effort = EffortClock(HPP, ([10.0, 20.0, 30.0], [5.0, 1.0, 5.0]))
    x = np.array([3, 9, 20, 35, 56, 4, 11, 25, 44, 70])
    i = np.repeat([1, 2], 5)
    for baseline in (change, effort, ChangePoint(CrowAMSAA)):
        with pytest.raises(ValueError, match="on a clock.*fall and then ris"):
            ARI.fit(x, i, baseline=baseline)
        with pytest.raises(ValueError, match="on a clock"):
            ARI.from_params([5.0, 0.5, 3.0], 0.6, baseline=baseline)
        with pytest.raises(ValueError, match="on a clock"):
            ARI.fit_bayes(x, i, baseline=baseline)


@pytest.mark.parametrize("ratio", [0.4, 3.0])
def test_ari_takes_a_constant_rate_that_changes_once(ratio):
    from surpyval.recurrent import HPP, ChangePoint

    baseline = ChangePoint(HPP, tau=10.0)
    model = ARI.from_params([0.5, ratio], 0.6, baseline=baseline)
    x = np.array([5.0, 10.0, 20.0, 40.0])
    calculated = model.mcf(x)
    simulated = model.mcf(x, items=20_000, random_state=3)
    np.testing.assert_allclose(simulated, calculated, rtol=0.03)


# ---------------------------------------------------------------------------
# A falling baseline: all of the intensity can be taken off.
#
# The intensity is max(lambda_0(t) - R, 0). Under a falling baseline it can
# reach 0 in the spell after a unit's last failure, and the compensator stops
# there. The likelihood used to count on, taking the area below 0 off it, so
# a long spell without a failure looked more likely the longer it lasted.
# ---------------------------------------------------------------------------

FALLING = {
    "CrowAMSAA": (CrowAMSAA, [3.0, 0.5]),
    "Duane": (Duane, [0.5, 0.6]),
    "CoxLewis": (CoxLewis, [-1.0, -0.05]),
    "GoelOkumoto": (GoelOkumoto, [12.0, 0.05]),
    "MusaOkumoto": (MusaOkumoto, [0.8, 0.4]),
}
MEMORIES = [(1, 0.3), (2, 0.15), (np.inf, 0.1)]


def _watched_to(end):
    """Two units, the second with one failure, watched to ``end``."""
    return handle_xicn(
        np.array([1.0, 4.0, 11.0, end, 2.0, end]),
        np.array([1, 1, 1, 1, 2, 2]),
        np.array([0, 0, 0, 1, 0, 1]),
    )


def _power_law_negll(params, m, end):
    """The likelihood of ``_watched_to(end)`` for ``lambda_0(t) = b / a
    (t / a) ** (b - 1)``, ``b < 1``, from the time at which the intensity
    reaches 0 in closed form. Also the number of spells that pass it."""
    rho, a, b = params
    ll, passed = 0.0, 0
    for failures in ([1.0, 4.0, 11.0], [2.0]):
        before, reduction, history = 0.0, 0.0, []
        for t in [*failures, end]:
            stop = t
            if reduction > 0:
                zero = a * (reduction * a / b) ** (1 / (b - 1))
                stop = min(t, max(zero, before))
                passed += zero < t
            ll -= (stop / a) ** b - (before / a) ** b
            ll += reduction * (stop - before)
            if t != end:
                history.append(b / a * (t / a) ** (b - 1))
                ll += np.log(history[-1] - reduction)
                reduction = ari_reduction(history, rho, m)
            before = t
    return -ll, passed


@pytest.mark.parametrize("m, rho", MEMORIES)
def test_the_likelihood_stops_where_the_intensity_reaches_zero(m, rho):
    params = [rho, 3.0, 0.5]
    spells = []
    for end in (12.0, 100.0, 5000.0):
        want, passed = _power_law_negll(params, m, end)
        spells.append(passed)
        negll = ARI.create_negll_func(_watched_to(end), CrowAMSAA, m)
        assert negll(np.array(params)) == pytest.approx(want, rel=1e-12)
    # neither unit has passed the time by 12, one or both by 100
    assert spells[0] == 0 < spells[1] <= spells[2] == 2


@pytest.mark.parametrize("name", FALLING)
@pytest.mark.parametrize("m, rho", MEMORIES)
def test_a_unit_that_fails_no_more_adds_nothing_to_the_likelihood(
    name, m, rho
):
    """Once the intensity is 0, watching for longer says nothing."""
    baseline, params = FALLING[name]
    at = np.array([rho, *params])
    long, longer = (
        ARI.create_negll_func(_watched_to(end), baseline, m)(at)
        for end in (2e3, 2e5)
    )
    assert np.isfinite(long)
    assert longer == pytest.approx(long, rel=1e-12)


@pytest.mark.parametrize("name", FALLING)
@pytest.mark.parametrize("m, rho", MEMORIES)
def test_the_derivatives_past_the_end_of_failures(name, m, rho):
    """The gradient, by hand and by autograd, against central differences of
    the likelihood, and the second derivatives against those of the
    gradient: the time at which the intensity reaches 0 moves with the
    parameters."""
    baseline, params = FALLING[name]
    at = np.array([rho, *params])
    negll = ARI.create_negll_func(_watched_to(300.0), baseline, m)

    def differences(f, h):
        steps = np.diag(h * np.abs(at))
        return np.array(
            [(f(at + d) - f(at - d)) / (2 * d.sum()) for d in steps]
        )

    gradient = autograd.grad(negll)(at)
    np.testing.assert_allclose(
        gradient, differences(negll, 1e-6), rtol=1e-6, atol=1e-6
    )
    if hasattr(negll, "value_and_grad"):
        value, by_hand = negll.value_and_grad(at)
        assert value == pytest.approx(negll(at), rel=1e-14)
        np.testing.assert_allclose(by_hand, gradient, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        autograd.hessian(negll)(at),
        differences(autograd.grad(negll), 1e-5),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("m", [1, np.inf])
def test_an_intensity_that_steps_down_to_zero(m):
    """A rate that drops to 0.4 of itself at 20, with 0.7 of it or more
    taken off by then: the exposure ends at 20."""
    from surpyval.recurrent import HPP, ChangePoint

    rho, rate = 0.7, 0.3
    want = 0.0
    for failures in ([1.0, 4.0, 11.0], [2.0]):
        before, left, history = 0.0, rate, []
        for t in failures:
            want += left * (t - before) - np.log(left)
            history.append(rate)
            left = rate - ari_reduction(history, rho, m)
            before = t
        want += left * (20.0 - before)
    baseline = ChangePoint(HPP, tau=20.0)
    negll = ARI.create_negll_func(_watched_to(300.0), baseline, m)
    assert negll(np.array([rho, rate, 0.4])) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("name", FALLING)
@pytest.mark.parametrize("m, rho", MEMORIES)
def test_the_residuals_and_the_bayesian_likelihood_agree(name, m, rho):
    """Each has its own code for the exposure of a spell."""
    from surpyval.recurrent.renewal.bayes import RowsLogLik

    baseline, params = FALLING[name]
    data = _watched_to(300.0)
    model = ARI.from_params(params, rho, m=m, baseline=baseline)
    exposure = ARI._rescaled_increments(model, data)
    assert np.all(exposure > 0)
    failures = data.c == 0
    lam = np.asarray(model.model.iif(data.x[failures]))
    reduction = [
        0.0,
        ari_reduction(lam[:1], rho, m),
        ari_reduction(lam[:2], rho, m),
        0.0,
    ]
    ll = np.log(lam - reduction).sum() - exposure.sum()
    rows = np.array([[rho, *params], [0.9 * rho, *params]])
    negll = ARI.create_negll_func(data, baseline, m)
    assert -negll(rows[0]) == pytest.approx(ll, rel=1e-12)
    np.testing.assert_allclose(
        RowsLogLik("ARI", data, baseline, m)(rows),
        [-negll(row) for row in rows],
        rtol=1e-12,
    )


@pytest.mark.parametrize("m, rho", [(1, 0.2), (np.inf, 0.1)])
def test_a_falling_baseline_is_recovered(m, rho):
    """The fit went to a rho of about 0.8 with ``m = 1``, and found no
    starting value with a long memory."""
    truth = np.array([rho, 5.0, 0.5])
    model = ARI.from_params(truth[1:], rho, m=m, baseline=CrowAMSAA)
    data = model.time_terminated_simulation_data(
        200.0, items=100, random_state=0
    )
    fit = ARI.fit(data, m=m)
    assert fit.maximum in PASSED_CHECKS
    assert np.all(np.abs(fit.params - truth) < 4 * fit.standard_errors())


def test_the_higher_of_two_maxima_under_a_falling_baseline():
    """From the plain fit of the baseline alone the search ends at a
    likelihood 5.6 lower, with an intensity that falls seven times as
    fast."""
    model = ARI.from_params([-0.5, -0.02], 0.05, m=np.inf, baseline=CoxLewis)
    data = model.time_terminated_simulation_data(
        150.0, items=20, random_state=16
    )
    fit = ARI.fit(data, m=np.inf, baseline=CoxLewis)
    near = ARI.fit(data, m=np.inf, baseline=CoxLewis, init=[0.1, -0.3, -0.01])
    assert fit.neg_ll() <= near.neg_ll() + 1e-6


@pytest.mark.parametrize("m, seed", [(1, 3), (2, 3), (1, 5)])
def test_a_strong_repair_is_not_taken_for_a_falling_baseline(m, seed):
    """Repairs that take off nearly all of a slowly rising intensity leave
    failures that thin out with time. The plain fit of the baseline then
    falls, which left ``rho = 0.5`` and ``0.9`` no intensity at some failure:
    only 0.1 was searched from, and the fit was a baseline that falls with
    next to no repair, up to 16 lower in log-likelihood, and "verified"."""
    truth = [0.97, 50.0 / 40 ** (1 / 1.05), 1.05]
    model = ARI.from_params(truth[1:], truth[0], m=m, baseline=CrowAMSAA)
    data = model.time_terminated_simulation_data(
        50.0, items=10, random_state=seed
    )
    fit = ARI.fit(data, m=m)
    near = ARI.fit(data, m=m, init=truth)
    assert fit.neg_ll() <= near.neg_ll() + 1e-6
    assert fit.rho > 0.8
