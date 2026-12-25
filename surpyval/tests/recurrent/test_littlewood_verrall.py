"""``LittlewoodVerrall``: exponential gaps whose rates are gamma.

The likelihood against a sum of Pareto densities written out, its limit
as alpha grows, recovery from simulated campaigns (seeds fixed before
the results were seen), the refusal where alpha has no estimate, the
predictions against closed forms, the bounds and saving.

No published fit is checked: none could be read (see DECISIONS.md).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import gamma

import surpyval as sp
from surpyval.recurrent import (
    JelinskiMoranda,
    LittlewoodVerrall,
    LittlewoodVerrallModel,
    MusaOkumoto,
    compare_predictions,
)
from surpyval.tests._helpers import PAST_TESTED

TRUTH = [3.0, 10.0, 2.0]


@pytest.fixture(scope="module")
def gaps():
    return LittlewoodVerrall.from_params(TRUTH).random(80, random_state=1)


@pytest.fixture(scope="module")
def fitted(gaps):
    return LittlewoodVerrall.fit(gaps, gaps=True)


def _direct(gaps, alpha, beta0, beta1, since=0.0, power=1):
    total = 0.0
    for i, t in enumerate(gaps, start=1):
        psi = beta0 + beta1 * i**power
        total += (
            np.log(alpha) + alpha * np.log(psi) - (alpha + 1) * np.log(psi + t)
        )
    psi = beta0 + beta1 * (len(gaps) + 1) ** power
    return total + alpha * np.log(psi / (psi + since))


def test_likelihood_is_the_sum_of_pareto_densities(gaps, fitted):
    assert fitted.log_likelihood == pytest.approx(
        _direct(gaps, *fitted.params), rel=1e-12
    )
    assert fitted.aic() == pytest.approx(6 - 2 * fitted.log_likelihood)
    # with the end of testing after the last failure
    since = 40.0
    later = LittlewoodVerrall.fit(
        np.append(gaps, since), c=[0] * 80 + [1], gaps=True
    )
    assert later.log_likelihood == pytest.approx(
        _direct(gaps, *later.params, since=since), rel=1e-12
    )
    # and as failure times
    times = LittlewoodVerrall.fit(np.cumsum(gaps))
    np.testing.assert_allclose(times.params, fitted.params, rtol=1e-6)
    quadratic = LittlewoodVerrall.fit(gaps, gaps=True, psi="quadratic")
    assert quadratic.log_likelihood == pytest.approx(
        _direct(gaps, *quadratic.params, power=2), rel=1e-12
    )
    assert quadratic.psi_form == "quadratic"


def test_fit_is_a_maximum_of_the_likelihood(gaps, fitted):
    assert fitted.maximum == "not proven"
    best = fitted.log_likelihood
    for k in range(3):
        for factor in (0.97, 1.03):
            params = fitted.params.copy()
            params[k] *= factor
            assert _direct(gaps, *params) < best
    # an independent search, in the model's own parameters
    res = minimize(
        lambda p: -_direct(gaps, *p) if p[0] > 0 and p[1] + p[2] > 0 else 1e9,
        fitted.params * 1.2,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000},
    )
    assert -res.fun == pytest.approx(best, abs=1e-6)


def test_limit_of_large_alpha_is_exponential_gaps(gaps):
    # psi = alpha (b0 + b1 i): the gaps' density tends to an
    # exponential's with mean b0 + b1 i
    b0, b1 = 4.0, 1.5
    mean = b0 + b1 * np.arange(1, 81)
    exponential = np.sum(-np.log(mean) - gaps / mean)
    previous = np.inf
    for alpha in (1e2, 1e4, 1e6):
        gap = abs(_direct(gaps, alpha, alpha * b0, alpha * b1) - exponential)
        assert gap < previous
        previous = gap
    assert previous < 1e-3


@pytest.mark.parametrize("n", [150, 400])
@pytest.mark.parametrize("psi", ["linear", "quadratic"])
def test_recovery_from_simulated_campaigns(n, psi):
    # Seed fixed before the run: each estimate within 3 standard errors.
    params = TRUTH if psi == "linear" else [3.0, 10.0, 0.05]
    truth = LittlewoodVerrall.from_params(params, psi=psi)
    data = truth.random(n, random_state=20261120)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = LittlewoodVerrall.fit(data, gaps=True, psi=psi)
    z = (model.params - params) / model.standard_errors()
    print(n, psi, model.params, z)
    assert np.all(np.abs(z) < 3.0), z


def test_gaps_with_no_extra_scatter_are_refused():
    # exponential gaps with a growing mean: the model's limit
    rng = np.random.default_rng(0)
    gaps = rng.exponential(1.0, 60) * (5 + np.arange(60))
    with pytest.raises(ValueError) as error:
        LittlewoodVerrall.fit(gaps, gaps=True)
    message = str(error.value)
    assert "no more scattered than exponential times" in message
    assert "alpha has no estimate" in message
    assert "keeps rising as alpha grows without bound" in message
    assert "MusaOkumoto or GoelOkumoto" in message
    assert "JelinskiMoranda" in message
    # and gaps with no scatter at all
    with pytest.raises(ValueError, match="alpha has no estimate"):
        LittlewoodVerrall.fit(np.cumsum(5.0 + np.arange(30.0)))


def test_predictions_are_the_closed_forms():
    model = LittlewoodVerrall.from_params(TRUTH, n=20)
    psi = 10.0 + 2.0 * 21
    assert model.psi(21) == psi
    x = np.array([0.0, 5.0, 26.0, 260.0])
    np.testing.assert_allclose(
        model.next_failure_sf(x), (psi / (psi + x)) ** 3.0, rtol=1e-13
    )
    assert model.next_failure_mean() == pytest.approx(psi / 2.0)
    assert model.mtbf() == model.next_failure_mean()
    median = model.next_failure_qf(0.5)
    assert model.next_failure_sf(median) == pytest.approx(0.5, rel=1e-12)
    np.testing.assert_allclose(
        model.next_failure_sf(model.next_failure_qf([0.1, 0.9])),
        [0.9, 0.1],
        rtol=1e-12,
    )
    assert model.current_rate() == pytest.approx(3.0 / psi)
    np.testing.assert_allclose(
        model.current_rate_qf([0.05, 0.95]),
        gamma.ppf([0.05, 0.95], 3.0, scale=1 / psi),
    )
    # the predictive is the exponential averaged over the rate
    rates = gamma.ppf((np.arange(20000) + 0.5) / 20000, 3.0, scale=1 / psi)
    assert model.next_failure_sf(26.0) == pytest.approx(
        np.mean(np.exp(-rates * 26.0)), rel=1e-3
    )
    quadratic = LittlewoodVerrall.from_params(
        [3.0, 10.0, 0.05], n=20, psi="quadratic"
    )
    assert quadratic.psi(21) == pytest.approx(10.0 + 0.05 * 441)


def test_an_infinite_mean_is_refused_with_the_median_to_use():
    model = LittlewoodVerrall.from_params([0.8, 10.0, 2.0], n=5)
    with pytest.raises(ValueError) as error:
        model.next_failure_mean()
    assert "alpha = 0.8 is not above 1" in str(error.value)
    assert "next_failure_qf(0.5)" in str(error.value)
    assert np.isfinite(model.next_failure_qf(0.5))
    with pytest.raises(ValueError, match="infinite"):
        model.mtbf()


def test_alpha_bound_by_the_likelihood_ratio(gaps, fitted):
    lower, upper = fitted.param_cb("alpha", alpha_ci=0.5)
    assert lower < fitted.alpha < upper and np.isfinite(upper)
    best = fitted.log_likelihood
    drop = 0.5 * 0.454936423119572  # chi-squared(1) at 0.5

    def profile(alpha):
        res = minimize(
            lambda u: -_direct(
                gaps,
                alpha,
                *fitted._data.betas(*np.exp(u)),
            ),
            np.log(fitted._data.ends(*fitted.params[1:])),
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000},
        )
        return -res.fun

    for end in (lower, upper):
        assert best - profile(end) == pytest.approx(drop, abs=1e-5)
    assert fitted.param_cb("alpha", 0.25, "upper") == pytest.approx(upper)
    # at 95% the limit of no scatter is inside: no upper bound
    wide = fitted.param_cb("alpha")
    assert wide[0] < lower and wide[1] == np.inf
    assert fitted.param_cb("alpha", bound="upper") == np.inf


def _held_profile(gaps, k, value):
    """The greatest log-likelihood with parameter ``k`` of ``[alpha,
    beta0, beta1]`` held at ``value``, ``psi`` kept positive at every
    failure: a search of the test's own over the other two (the log of
    alpha; the other beta), from several starts."""
    n = len(gaps)

    def neg(u, a_start):
        theta = np.empty(3)
        theta[k] = value
        free = [j for j in range(3) if j != k]
        theta[free] = [np.exp(u[0]), u[1]] if k != 0 else np.exp(u)
        alpha, beta0, beta1 = theta
        if min(beta0 + beta1, beta0 + beta1 * (n + 1)) <= 0:
            return 1e300
        v = -_direct(gaps, alpha, beta0, beta1)
        return v if np.isfinite(v) else 1e300

    best = np.inf
    for a in (1.5, 3.0, 10.0, 100.0):
        # psi near the mean gap's scale times (alpha - 1)
        scale = max(a - 1.0, 0.5) * float(np.mean(gaps))
        if k == 0:
            starts = [np.log([scale / 2, scale / (2 * n)])]
        elif k == 1:
            starts = [[np.log(a), (scale - value) / n], [np.log(a), 0.0]]
        else:
            starts = [[np.log(a), scale / 2], [np.log(a), 1.0 - value]]
        for start in starts:
            res = minimize(
                neg,
                start,
                args=(a,),
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 8000},
            )
            best = min(best, res.fun)
    return -best


@pytest.mark.parametrize("name, k", [("beta0", 1), ("beta1", 2)])
def test_beta_bounds_by_the_likelihood_ratio(gaps, fitted, name, k):
    # #1634: beta0 and beta1 have the profile-likelihood interval too.
    # At 50% each end is where the likelihood maximised over the other
    # two with it held there, found by a search of the test's own, has
    # dropped by half the chi-squared(1) quantile.
    lower, upper = fitted.param_cb(name, alpha_ci=0.5, method="lr")
    assert lower < fitted.params[k] < upper
    drop = 0.5 * 0.454936423119572  # chi-squared(1) at 0.5
    best = fitted.log_likelihood
    for end in (lower, upper):
        assert best - _held_profile(gaps, k, end) == pytest.approx(
            drop, abs=1e-4
        )
    one = fitted.param_cb(name, alpha_ci=0.25, bound="upper", method="lr")
    assert one == pytest.approx(upper, rel=1e-6)


def test_beta_bounds_run_to_the_limit_of_no_scatter(gaps, fitted):
    # At 95% the limit of no scatter (alpha growing without bound, psi
    # growing with it) is inside: psi = alpha m(i), so beta0 and beta1
    # run to infinity with the signs of the limit's mean line m0 + m1 i.
    # Along that side the profile levels off at the limit's deviance.
    ll, first, last = fitted._data.limit_fit()
    deviance = 2 * (fitted.log_likelihood - ll)
    assert deviance < 3.841458820694124
    m = fitted._data.betas(first, last)
    for name, k, slope in (("beta0", 1, m[0]), ("beta1", 2, m[1])):
        bounds = fitted.param_cb(name, method="lr")
        side = 1 if slope > 0 else 0
        assert bounds[side] == np.sign(slope) * np.inf
        assert np.isfinite(bounds[1 - side])
        far = 2 * (
            fitted.log_likelihood
            - _held_profile(gaps, k, np.sign(slope) * 1e6)
        )
        assert far == pytest.approx(deviance, abs=1e-3)


def test_wald_bounds_and_refusals(fitted):
    se = fitted.standard_errors()
    z = 1.959963984540054
    np.testing.assert_allclose(
        fitted.param_cb("beta1"),
        fitted.params[2] + np.array([-z, z]) * se[2],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fitted.param_cb("alpha", method="wald"),
        fitted.alpha * np.exp(np.array([-z, z]) * se[0] / fitted.alpha),
        rtol=1e-12,
    )
    assert fitted.covariance().shape == (3, 3)
    # One campaign is one series: no independent units to resample (D2)
    for name in fitted.parameter_names:
        with pytest.raises(ValueError, match="one series of failures"):
            fitted.param_cb(name, method="bootstrap")
        # BCa's acceleration is the case jackknife's: none on one series
        with pytest.raises(ValueError, match="no independent units") as e:
            fitted.param_cb(name, method="bca")
        assert "method='parametric_bootstrap'" in str(e.value)
    with pytest.raises(ValueError, match="name"):
        fitted.param_cb("psi")
    given = LittlewoodVerrall.from_params(TRUTH, n=20)
    with pytest.raises(ValueError, match="LittlewoodVerrall.fit"):
        given.param_cb("alpha")
    with pytest.raises(ValueError, match="LittlewoodVerrall.fit"):
        given.aic()


def test_covariance_is_the_inverse_information_in_the_parameters(gaps, fitted):
    from surpyval.utils.linalg import numerical_hessian

    hessian = numerical_hessian(
        lambda p: -_direct(gaps, *p), fitted.params.copy()
    )
    np.testing.assert_allclose(
        fitted.covariance(), np.linalg.inv(hessian), rtol=2e-3
    )


def test_from_params_refusals():
    with pytest.raises(ValueError, match="alpha is a gamma shape"):
        LittlewoodVerrall.from_params([0.0, 10.0, 2.0])
    with pytest.raises(ValueError) as error:
        LittlewoodVerrall.from_params([3.0, 10.0, -1.0], n=12)
    assert "psi(13) = beta0 + beta1 * 13 = -3 is not positive" in str(
        error.value
    )
    with pytest.raises(ValueError, match="three finite numbers"):
        LittlewoodVerrall.from_params([3.0, 10.0])
    with pytest.raises(ValueError, match="psi"):
        LittlewoodVerrall.from_params(TRUTH, psi="cubic")
    with pytest.raises(ValueError, match="whole number of at least 0"):
        LittlewoodVerrall.from_params(TRUTH, n=-1)


def test_data_refusals(gaps):
    with pytest.raises(ValueError, match="at least 5 failures"):
        LittlewoodVerrall.fit([1.0, 3.0, 7.0, 15.0])
    with pytest.raises(ValueError, match="times between failures are 0"):
        LittlewoodVerrall.fit([1.0, 3.0, 3.0, 7.0, 15.0, 40.0])
    with pytest.raises(ValueError, match="Littlewood-Verrall"):
        LittlewoodVerrall.fit([1.0, np.nan, 3.0, 7.0, 15.0, 40.0])
    with pytest.raises(ValueError, match="psi"):
        LittlewoodVerrall.fit(gaps, gaps=True, psi="cubic")
    with pytest.raises(ValueError, match="size is the number of failures"):
        LittlewoodVerrall.from_params(TRUTH).random(0)
    assert (
        repr(LittlewoodVerrall)
        == "LittlewoodVerrall: rate-uncertainty model fitter"
    )


def test_draws_are_seeded_and_follow_the_model():
    truth = LittlewoodVerrall.from_params(TRUTH)
    np.testing.assert_array_equal(
        truth.random(10, random_state=3), truth.random(10, random_state=3)
    )
    # the 30th gap: Pareto with psi(30) = 70; its median over many draws
    draws = np.array(
        [truth.random(30, random_state=s)[-1] for s in range(2000)]
    )
    median = 70.0 * (2 ** (1 / 3.0) - 1)
    assert np.median(draws) == pytest.approx(median, rel=0.1)


def test_save_and_load_and_the_data_frame(gaps, fitted):
    import pandas as pd

    back = LittlewoodVerrallModel.from_dict(fitted.to_dict())
    np.testing.assert_array_equal(back.params, fitted.params)
    assert back.n == 80 and back.psi_form == "linear"
    np.testing.assert_allclose(
        back.next_failure_sf([5.0, 50.0]), fitted.next_failure_sf([5.0, 50.0])
    )
    np.testing.assert_allclose(
        back.param_cb("beta0"), fitted.param_cb("beta0"), rtol=1e-12
    )
    assert isinstance(sp.from_json(fitted.to_json()), LittlewoodVerrallModel)
    assert "Littlewood-Verrall SurPyval Model" in repr(back)
    df = pd.DataFrame({"gap": gaps})
    framed = LittlewoodVerrall.fit_from_df(df, x_col="gap", gaps=True)
    np.testing.assert_array_equal(framed.params, fitted.params)


def test_it_takes_part_in_compare_predictions(gaps):
    result = compare_predictions(
        np.cumsum(gaps), [LittlewoodVerrall, MusaOkumoto, JelinskiMoranda], 40
    )
    made = result.predicted("LittlewoodVerrall")
    assert made.sum() >= 30
    k = int(np.flatnonzero(made)[0])
    i = result.steps[k]
    model = LittlewoodVerrall.fit(np.cumsum(gaps)[:i])
    assert result.u["LittlewoodVerrall"][k] == pytest.approx(
        1 - model.next_failure_sf(result.gaps[k]), rel=1e-10
    )
    psi = model.psi(i + 1)
    assert result.log_density["LittlewoodVerrall"][k] == pytest.approx(
        np.log(model.alpha)
        + model.alpha * np.log(psi)
        - (model.alpha + 1) * np.log(psi + result.gaps[k]),
        rel=1e-10,
    )


@pytest.mark.parametrize("name", ["alpha", "beta0", "beta1"])
def test_one_sided_lr_at_one_half_is_the_estimate(fitted, name):
    # (#1698) The signed root of the deviance is 0 at the estimate alone: the
    # one-sided bound at alpha_ci = 0.5 is the estimate.
    k = fitted.parameter_names.index(name)
    for bound in ("lower", "upper"):
        got = fitted.param_cb(name, 0.5, bound, method="lr")
        assert got == pytest.approx(fitted.params[k], rel=1e-6)


def test_beta_sides_against_the_limits_signs_run_to_it_held():
    # psi must stay positive at the first gap and the last, so beta0 runs
    # to -inf only with beta1 and alpha to +inf: exponential gaps with
    # means m0 + m1 i, m0 = beta0 / alpha held to 0 or below. Where the
    # limit's own fit has m0 > 0, its best there is on m0 = 0, means
    # m1 i, whose scale is the exposure over the failures; for beta1
    # against m1 > 0, constant means. Dev's walk read the beta0 profile
    # level at that deviance as the edge, and a side search without the
    # limit read the arithmetic giving way (alpha near 1e36) as a
    # crossing at -1e23.
    gaps = np.array(
        [2, 1, 9, 3, 1, 4, 22, 2, 6, 3, 38, 5, 2, 11, 7, 61, 4, 9, 3, 15]
        + [88, 6, 13, 40],
        dtype=float,
    )
    since = 400.0 - gaps.sum()
    x = np.append(np.cumsum(gaps), 400.0)
    c = np.zeros(x.size, int)
    c[-1] = 1
    model = LittlewoodVerrall.fit(x, c)
    _, first, last = model._data.limit_fit()
    m0, m1 = model._data.betas(first, last)
    assert m0 > 0 and m1 > 0
    n = gaps.size
    i = np.arange(1.0, n + 2.0)
    held = {}
    for k, w in ((1, i), (2, np.ones(n + 1))):
        scale = (np.sum(gaps / w[:-1]) + since / w[-1]) / n
        mean = scale * w
        ll = np.sum(-np.log(mean[:-1]) - gaps / mean[:-1]) - since / mean[-1]
        held[k] = 2 * (model.log_likelihood - ll)
    assert held[1] == pytest.approx(0.2942069, abs=1e-6)
    assert held[2] == pytest.approx(13.94355, abs=1e-4)

    # The profile far along beta0's lower side is on that limit: alpha
    # and beta1 = -beta0 (1 + r) free, a search of the test's own (on the
    # likelihood written to keep its digits as alpha grows, which
    # test_likelihood_is_the_sum_of_pareto_densities checks; the sum
    # written out loses them at alpha near 1e16)
    data = model._data

    def neg(u, beta0):
        alpha, beta1 = np.exp(u[0]), -beta0 * (1 + np.exp(u[1]))
        v = -data.log_likelihood(alpha, *data.ends(beta0, beta1))
        return v if np.isfinite(v) else 1e300

    best = min(
        minimize(
            neg,
            [np.log(1e4) + a, r],
            args=(-1e4,),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 6000},
        ).fun
        for a in (-2.0, 0.0, 2.0)
        for r in (-8.0, -4.0, 0.0)
    )
    far = 2 * (model.log_likelihood + best)
    assert far == pytest.approx(held[1], abs=1e-5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", PAST_TESTED)
        # below crit at every level: the edge, without a warning
        assert model.param_cb("beta0", 0.01, "lower", "lr") == -np.inf
        # 13.94 is below 1e-10's 41.82, above 0.01's 6.63: the edge, and
        # a crossing short of the limit
        assert model.param_cb("beta1", 1e-10, "lower", "lr") == -np.inf
        assert np.isfinite(model.param_cb("beta1", 0.01, "lower", "lr"))


# -- the parametric bootstrap (#1730) -------------------------------------
#
# The campaign simulated again under the fit: failure i's rate is gamma
# (alpha, psi(i)) and its gap exponential at that rate, so the gap is
# Pareto, P(gap > t) = (psi(i) / (psi(i) + t))**alpha (Littlewood and
# Verrall 1973), and 1 - that is uniform. Checked by the Dvoretzky-Kiefer-
# Wolfowitz bound (Massart 1990) at 1e-6; seed and sizes fixed first.

PB_SEED = 20261212
PB_DRAWS = 4000
PB_LEVEL = 1e-6


def test_parametric_bootstrap_gaps_are_pareto_at_each_psi(fitted):
    sim = fitted._simulation()
    rng = np.random.default_rng(PB_SEED)
    psi = fitted.psi(np.arange(1, fitted.n + 1))
    u = []
    for _ in range(PB_DRAWS // fitted.n + 1):
        x, c = sim.draw(rng)
        assert c is None and x.size == fitted.n
        u.append(1.0 - (psi / (psi + x)) ** fitted.alpha)
    u = np.sort(np.concatenate(u))
    ecdf = np.arange(1, u.size + 1) / u.size
    gap = np.maximum(np.abs(ecdf - u), np.abs(ecdf - 1 / u.size - u))
    assert np.max(gap) <= np.sqrt(np.log(2.0 / PB_LEVEL) / (2.0 * u.size))


def test_parametric_bootstrap_runs_to_the_same_end_of_testing(gaps):
    model = LittlewoodVerrall.fit(
        np.append(gaps, 30.0), c=[0] * len(gaps) + [1], gaps=True
    )
    T = float(np.sum(gaps) + 30.0)
    sim = model._simulation()
    rng = np.random.default_rng(PB_SEED)
    for _ in range(50):
        x, c = sim.draw(rng)
        assert c[-1] == 1 and not np.any(c[:-1])
        np.testing.assert_allclose(x.sum(), T, rtol=1e-12)
        assert np.all(x[:-1] > 0) and x[-1] >= 0


def test_parametric_bootstrap_leaves_a_runaway_alpha_out(gaps):
    # A refit with no finite alpha is a run-off of a shape, beta0 and
    # beta1 moving with it: it has no value of any parameter, so it is
    # left out of each bound and counted (DECISIONS, #1684 (b)).
    from surpyval.recurrent.software.littlewood_verrall import _RunOff

    model = LittlewoodVerrall.fit(gaps[:60], gaps=True)
    sim = model._simulation()
    rng = np.random.default_rng(1)
    refits = []
    for _ in range(40):
        try:
            refits.append(sim.refit(sim.draw(rng)))
        except ValueError:
            pass
    ran_off = sum(isinstance(r, _RunOff) for r in refits)
    assert 0 < ran_off < len(refits) / 2
    assert all(
        np.isnan(r.params).all() for r in refits if isinstance(r, _RunOff)
    )
    with pytest.warns(UserWarning, match="undetermined"):
        lo, hi = model.param_cb(
            "alpha", method="parametric_bootstrap", n_boot=40, random_state=1
        )
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= model.alpha <= hi


def test_parametric_bootstrap_refusals(fitted):
    with pytest.raises(ValueError, match="one series") as e:
        fitted.param_cb("beta0", method="bootstrap")
    assert "method='parametric_bootstrap'" in str(e.value)
    given = LittlewoodVerrall.from_params(TRUTH, n=20)
    with pytest.raises(ValueError, match="does not hold its failure times"):
        given.param_cb("alpha", method="parametric_bootstrap")


def test_parametric_bootstrap_psi_not_positive_past_the_data(gaps):
    # A campaign tested on past its last failure whose fitted psi falls
    # to 0 just past the data: a simulated campaign that would need psi(i)
    # <= 0 there has no value of any parameter, counted in the one warning,
    # and past half of the refits the bound is refused (nan), the engine's
    # rule (DECISIONS, #1684).
    from surpyval.recurrent.software.littlewood_verrall import _RunOff

    model = LittlewoodVerrall.fit(
        np.append(gaps, 1e4), c=[0] * len(gaps) + [1], gaps=True
    )
    n = model.n
    # psi(i) = beta0 + beta1 i, positive at every failure, 0 at n + 1
    model.params = np.array([model.alpha, float(n + 1), -1.0])
    sim = model._simulation()
    rng = np.random.default_rng(3)
    assert isinstance(sim.refit(sim.draw(rng)), _RunOff)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model.param_cb(
            "alpha", method="parametric_bootstrap", n_boot=20, random_state=1
        )
    said = " ".join(str(w.message) for w in caught)
    assert np.isnan(out).all()
    assert "psi(i) <= 0" in said and "more than half" in said


def test_parametric_bootstrap_flags_only_campaigns_that_reach_psi_zero():
    # psi falls to 0 well past the data, so most simulated campaigns pass
    # their end of testing first: only those that reach a failure whose
    # psi(i) <= 0 before it have no value. Their share is checked against
    # an independent simulation gap by gap, each share within the
    # Hoeffding half-width at 1e-6 of the truth (so the two within twice
    # it); seed and sizes fixed first. The bound stays finite.
    truth = LittlewoodVerrall.from_params([3, 100, -2])
    g = truth.random(40, random_state=2)
    end = 0.5 * np.median(g[-10:])
    model = LittlewoodVerrall.fit(
        np.append(g, end), c=[0] * 40 + [1], gaps=True
    )
    T = float(np.sum(g) + end)
    alpha = model.alpha
    sim = model._simulation()
    rng = np.random.default_rng(PB_SEED)
    draws = 4000
    flagged = sum(sim.draw(rng) is None for _ in range(draws)) / draws
    other = np.random.default_rng(PB_SEED + 1)
    reached = 0
    for _ in range(draws):
        total, i = 0.0, 1
        while total <= T:
            psi = float(model.psi(i))
            if psi <= 0:
                reached += 1
                break
            total += other.exponential(1.0 / other.gamma(alpha, 1.0 / psi))
            i += 1
    half = np.sqrt(np.log(2.0 / PB_LEVEL) / (2.0 * draws))
    assert 0 < flagged < 0.5
    assert abs(flagged - reached / draws) <= 2 * half
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = model.param_cb(
            "alpha", method="parametric_bootstrap", n_boot=200, random_state=1
        )
    assert np.isfinite(lo) and np.isfinite(hi)


def test_parametric_bootstrap_untimed_psi_not_positive_has_no_value():
    # The same for a campaign run to its n failures, with psi hand-set to
    # 0 at the last of them: every draw reaches it, so the bound is nan.
    model = LittlewoodVerrall.fit(
        LittlewoodVerrall.from_params(TRUTH).random(40, random_state=4),
        gaps=True,
    )
    model.params = np.array([model.alpha, 40.0, -1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model.param_cb(
            "alpha", method="parametric_bootstrap", n_boot=20, random_state=1
        )
    assert np.isnan(out).all()
    assert "psi(i) <= 0" in " ".join(str(w.message) for w in caught)


def test_parametric_bootstrap_untimed_psi_zero_past_n_is_not_reached():
    # psi(n) > 0 and psi(n + 1) = 0: a campaign run to its n failures never
    # reaches the failure where the model is not defined, so no draw is
    # flagged.
    model = LittlewoodVerrall.fit(
        LittlewoodVerrall.from_params(TRUTH).random(40, random_state=4),
        gaps=True,
    )
    model.params = np.array([model.alpha, 41.0, -1.0])
    sim = model._simulation()
    rng = np.random.default_rng(PB_SEED)
    assert all(sim.draw(rng) is not None for _ in range(200))


def test_issue_1907_no_bca_reason_is_jelinski_morandas():
    # One reason, kept in one place: the refusal of method="bca" reads
    # the Jelinski-Moranda model's text, not a copy of it.
    from surpyval.recurrent.software import jelinski_moranda as jm
    from surpyval.recurrent.software import littlewood_verrall as lv

    assert lv._NO_BCA is jm._NO_BCA
