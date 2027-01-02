"""The likelihood-ratio ``param_cb`` with a covariate far from 0 (#2043).

The baseline reported is at ``Z = 0``: with the covariate near 200 the scale
there moves by ``exp(200 beta)`` as the coefficient moves over its interval.
The walk along the profile stopped where the scale was 1e8 times its
estimate, and gave the side as open, with a warning.

Adding a constant to the covariate moves the baseline and nothing else, so
the other parameters' intervals are those with the covariate near 0; the
scale's own are checked by the likelihood there.
"""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import no_warnings


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2)
    z = rng.normal(size=30)
    return 10 * rng.weibull(2, 30) * np.exp(-0.5 * z), z[:, None]


def _bounds(model, name, **kw):
    return no_warnings(model.param_cb, name, method="lr", **kw)


@pytest.mark.parametrize("far", [60.0, 200.0, -200.0])
@pytest.mark.parametrize(
    "fitter, unmoved",
    [
        (sp.WeibullAFT, ["beta", "coef_0"]),
        (sp.AFT(sp.Exponential), ["coef_0"]),
        (sp.WeibullPH, ["beta", "coef_0"]),
    ],
    ids=["WeibullAFT", "ExponentialAFT", "WeibullPH"],
)
def test_the_other_intervals_do_not_move(data, fitter, unmoved, far):
    x, Z = data
    near, away = fitter.fit(x, Z), fitter.fit(x, Z + far)
    for name in unmoved:
        np.testing.assert_allclose(
            _bounds(away, name, alpha_ci=0.01),
            _bounds(near, name, alpha_ci=0.01),
            rtol=1e-7,
        )


def _least_deviance(x, Z, model, log_alpha):
    """The deviance of a ``WeibullAFT`` with ``log(alpha)`` at ``Z = 0``
    held, least over the shape and the scale at the covariate's mean (the
    coefficient is then what joins the two scales)."""
    centre = Z.mean()

    def neg_ll(at):
        beta = np.exp(at[0])
        coef = (log_alpha - at[1]) / centre
        log_h = beta * (np.log(x) - at[1] + coef * (Z[:, 0] - centre))
        return -np.sum(np.log(beta) - np.log(x) + log_h - np.exp(log_h))

    alpha, beta, coef = model.params
    start = [np.log(beta), np.log(alpha) - coef * centre]
    found = minimize(
        neg_ll,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-11, "fatol": 1e-12, "maxiter": 4000},
    )
    return 2 * (found.fun - model.neg_ll())


@pytest.mark.parametrize("far", [60.0, 200.0, -200.0])
def test_the_scale_at_0_ends_where_the_deviance_is_critical(data, far):
    x, Z = data
    model = sp.WeibullAFT.fit(x, Z + far)
    ends = _bounds(model, "alpha")
    assert 0 < ends[0] < model.params[0] < ends[1] < np.inf
    for end in ends:
        np.testing.assert_allclose(
            _least_deviance(x, Z + far, model, np.log(end)),
            chi2.ppf(0.95, 1),
            rtol=1e-6,
        )
    # one side alone, at half the level, is the same end
    for bound, end in zip(("lower", "upper"), ends):
        one = _bounds(model, "alpha", alpha_ci=0.025, bound=bound)
        np.testing.assert_allclose(one, end, rtol=1e-6)


def test_a_scale_past_the_largest_double_stays_open(data):
    # The scale's upper end at Z = 0 is near e^900; the coefficient's is
    # found all the same
    x, Z = data
    model = sp.WeibullAFT.fit(x, Z + 1500.0)
    with pytest.warns(RuntimeWarning, match="bound is open"):
        assert model.param_cb("alpha", method="lr")[1] == np.inf
    np.testing.assert_allclose(
        _bounds(model, "coef_0"),
        _bounds(sp.WeibullAFT.fit(x, Z), "coef_0"),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "baseline, make",
    [(sp.LogLogistic, sp.PO), (sp.Gompertz, sp.AFT)],
    ids=["LogLogisticPO", "GompertzAFT"],
)
def test_other_kinds_and_baselines(baseline, make):
    # With this Gompertz the walk did find an end, 0.513 for 0.661, with no
    # warning of that side, on the coefficient of the covariate far from 0
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(30, 2))
    x = 10 * rng.weibull(2, 30) * np.exp(Z @ [-0.5, 0.3])
    fitter = make(baseline)
    near, away = fitter.fit(x, Z), fitter.fit(x, Z + [-200.0, 0.0])
    for name in ("coef_0", "coef_1"):
        np.testing.assert_allclose(
            _bounds(away, name), _bounds(near, name), rtol=1e-7
        )


@pytest.mark.parametrize("far", [0.0, 100.0, -200.0])
def test_a_side_with_a_far_end_has_it(far):
    # Two failures: the deviance on the coefficient's upper side rises as 4
    # times its log, and is past the critical value at 29.916068 (its profile
    # in 40 digits). The searches took it for one that levels off, and said
    # that there is no end; with a failure at a known age there is always one
    # (docs/proofs/direct_lr_bounds, Theorem 1)
    x = np.array([7.35] * 7 + [0.63])
    c = np.array([1, 0, 1, 1, 1, 1, 1, 0])
    z = np.array([0.24, 0.68, -0.59, -0.91, -1.99, 0.97, 0.02, 0.21])
    model = sp.WeibullAFT.fit(x, z[:, None] + far, c=c)
    lower, upper = model.param_cb("coef_0", alpha_ci=0.01, method="lr")
    np.testing.assert_allclose([lower, upper], [-3.348718, 29.916068], 1e-6)


@pytest.mark.parametrize("baseline", ["Normal", "Logistic"])
def test_a_location_that_moves_by_a_factor(baseline):
    # mu at Z = 0 is mu at the mean times e^(-120 coef): it is on the log of
    # its size that its ends are found (on mu itself, a Normal's lower end
    # was 4.5e-38 for 5.1e-39, with no warning)
    rng = np.random.default_rng(0)
    z = rng.normal(size=12)
    x = (10 + 3 * rng.normal(size=12)) * np.exp(-0.5 * z)
    c = (rng.random(12) < 0.2).astype(int)
    model = sp.AFT(getattr(sp, baseline)).fit(x, z[:, None] - 120.0, c=c)
    ends = _bounds(model, "mu")
    centre, dist = z.mean() - 120.0, getattr(sp, baseline)

    def least_deviance(mu_0):
        def neg_ll(at):
            # (the coefficient is what takes mu at the mean to mu_0)
            mu, sigma = np.exp(at)
            coef = (np.log(mu_0) - at[0]) / centre
            phi = np.exp(coef * (z - z.mean()))
            log_h = np.log(phi) + np.log(dist.hf(x * phi, mu, sigma))
            H = dist.Hf(x * phi, mu, sigma)
            return -np.sum(np.where(c == 0, log_h, 0) - H)

        mu, sigma, coef = model.params
        start = np.log([mu, sigma]) - coef * centre
        best = np.inf
        for shift in (-0.3, 0.0, 0.3):
            found = minimize(
                neg_ll,
                start + shift,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-11, "maxiter": 4000},
            )
            best = min(best, found.fun)
        return 2 * (best - model.neg_ll())

    for end in ends:
        np.testing.assert_allclose(
            least_deviance(end), chi2.ppf(0.95, 1), rtol=1e-5
        )


def test_a_location_whose_end_is_far_past_the_covariances_reach():
    # Six units: the profile goes 426 logs from the estimate, where the
    # covariance has 120. (The end was 7.0e-154, with no warning)
    x = np.array([15.75, 15.75, 5.31, 10.16, 8.78, 11.64])
    Z = np.array([-0.05, 0.36, -0.32, -0.88, -0.48, 0.95])
    second = np.array([-0.07, 0.56, 0.27, -0.01, 0.14, 0.7])
    model = sp.AFT(sp.Logistic).fit(
        x, np.column_stack([Z + 80, second]), c=[1, 0, 0, 0, 0, 0]
    )
    # (the end by a likelihood and a search written apart from these)
    lower = _bounds(model, "mu", alpha_ci=0.01, bound="two-sided")[0]
    np.testing.assert_allclose(np.log(lower), np.log(1.74e-216), atol=0.01)
