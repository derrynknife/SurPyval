"""The copula models' profile-likelihood (likelihood-ratio) bounds (#1636).

``param_cb``, ``cb``, ``kendall_tau_cb`` and ``spearman_rho_cb`` with
``method="lr"`` are the profile-likelihood interval over the joint
likelihood of the copula and its margins (Cox and Hinkley 1974 §9.3;
Meeker and Escobar 1998 §8.3; Joe 2014, ch. 5): the values of the
quantity whose profile deviance is below the chi-squared critical value
(``chi2_1(1 - alpha)`` two-sided, ``z(1 - alpha)**2`` one side). Each is
checked against that definition where the profile has a closed form:

- A Gaussian copula with normal margins fitted jointly is the bivariate
  normal, whose profile log-likelihood in the correlation, with the means
  and variances profiled out, is ``n/2 log(1 - rho^2) - n log(1 - rho
  r)`` (``r`` the sample correlation), so the deviance is ``n[2 log(1 -
  rho r) - log(1 - rho^2) - log(1 - r^2)]``.
- With both normal margins given already fitted (known), the likelihood
  is the copula's alone: the bivariate normal of the normal scores with
  known means and variances.
- The independence copula with exponential margins has the joint
  survival ``exp(-(l1 x1 + l2 x2))``, and the profile of ``psi = l1 x1 +
  l2 x2`` is found by Lagrange's condition ``r_j / l_j = T_j + mu x_j``.

The reference's crossings are solved with ``brentq`` on those closed
forms, independently of the package's search. A function of the
parameters is checked by the profile likelihood's invariance: Kendall's
tau of a Student-t copula is ``2/pi asin(rho)`` whatever ``nu``, so its
interval is the rho interval carried through.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval import multivariate as mv

TOL = 1e-6


def _crit(alpha, bound):
    return (
        chi2.ppf(1 - alpha, 1)
        if bound == "two-sided"
        else norm.ppf(1 - alpha) ** 2
    )


def _roots(deviance, at, lo, hi, alpha, bound):
    """The crossings of ``deviance`` with the critical value on each
    side of ``at``, within ``(lo, hi)``."""
    c = _crit(alpha, bound)
    lower = brentq(lambda p: deviance(p) - c, lo, at, xtol=1e-14)
    upper = brentq(lambda p: deviance(p) - c, at, hi, xtol=1e-14)
    return {"two-sided": [lower, upper], "lower": [lower], "upper": [upper]}[
        bound
    ]


@pytest.fixture(scope="module")
def normal_pairs():
    rng = np.random.default_rng(1636)
    return rng.multivariate_normal([10, 20], [[4, 3], [3, 9]], size=40)


@pytest.fixture(scope="module")
def bivariate_normal(normal_pairs):
    return mv.Gaussian.fit(
        normal_pairs, margins=[sp.Normal, sp.Normal], how="MLE"
    )


def _sample_r(z):
    a, b = z[:, 0] - z[:, 0].mean(), z[:, 1] - z[:, 1].mean()
    return np.mean(a * b) / np.sqrt(np.mean(a * a) * np.mean(b * b))


@pytest.mark.parametrize(
    "alpha, bound",
    [(0.05, "two-sided"), (0.05, "lower"), (0.1, "upper"), (0.2, "two-sided")],
)
def test_gaussian_with_normal_margins_is_the_bivariate_normal_profile(
    bivariate_normal, normal_pairs, alpha, bound
):
    n = len(normal_pairs)
    r = _sample_r(normal_pairs)
    np.testing.assert_allclose(bivariate_normal.params[0], r, atol=1e-6)

    def deviance(rho):
        return n * (
            2 * np.log1p(-rho * r) - np.log1p(-rho * rho) - np.log1p(-r * r)
        )

    want = _roots(deviance, r, -1 + 1e-12, 1 - 1e-12, alpha, bound)
    got = bivariate_normal.param_cb(
        "rho", alpha_ci=alpha, bound=bound, method="lr"
    )
    np.testing.assert_allclose(got, want, atol=TOL)


def test_one_parameter_measures_are_the_rho_interval_carried_through(
    bivariate_normal,
):
    # Kendall's tau 2/pi asin(rho), Spearman's rho 6/pi asin(rho / 2):
    # increasing in rho, so the profile interval carried through
    rho = bivariate_normal.param_cb("rho", method="lr")
    np.testing.assert_allclose(
        bivariate_normal.kendall_tau_cb(method="lr"),
        2 / np.pi * np.arcsin(rho),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        bivariate_normal.spearman_rho_cb(method="lr"),
        6 / np.pi * np.arcsin(rho / 2),
        rtol=1e-12,
    )
    upper = bivariate_normal.kendall_tau_cb(bound="upper", method="lr")
    np.testing.assert_allclose(
        upper,
        2
        / np.pi
        * np.arcsin(
            bivariate_normal.param_cb("rho", bound="upper", method="lr")[0]
        ),
        rtol=1e-12,
    )


def test_known_margins_profile_the_copula_alone(normal_pairs):
    # Both margins given fitted: IFM's copula stage is the whole
    # likelihood, the bivariate normal of the scores with known moments.
    margins = [sp.Normal.fit(normal_pairs[:, j]) for j in range(2)]
    model = mv.Gaussian.fit(normal_pairs, margins=margins)
    a, b = (
        (normal_pairs[:, j] - margins[j].params[0]) / margins[j].params[1]
        for j in range(2)
    )
    n = len(a)
    saa, sbb, sab = np.sum(a * a), np.sum(b * b), np.sum(a * b)

    def ll(rho):
        return -n / 2 * np.log1p(-rho * rho) - (saa - 2 * rho * sab + sbb) / (
            2 * (1 - rho * rho)
        )

    from scipy.optimize import minimize_scalar

    top = minimize_scalar(
        lambda p: -ll(p),
        bounds=(-0.999, 0.999),
        method="bounded",
        options={"xatol": 1e-12},
    ).x
    # (the bound, not the fit, is under test here: the IFM copula
    # stage's own search stops 1.5e-5 from this maximum, 1.3e-8 below
    # it in log-likelihood, which the bound's 1e-6 does not see)
    want = _roots(
        lambda p: 2 * (ll(top) - ll(p)),
        top,
        -1 + 1e-12,
        1 - 1e-12,
        0.05,
        "two-sided",
    )
    np.testing.assert_allclose(
        model.param_cb("rho", method="lr"), want, atol=TOL
    )


def test_student_t_tau_is_the_rho_interval_by_invariance():
    # Two parameters: tau is profiled as a function of them, and its
    # interval is the rho interval through 2/pi asin(rho) (tau does not
    # depend on nu), by the profile likelihood's invariance. (Data with
    # tail dependence, so nu has a finite maximum.)
    margins = [sp.Normal.from_params([10, 2]), sp.Normal.from_params([20, 3])]
    x = mv.StudentT.from_params([0.6, 4.0], margins).random(80, random_state=5)
    model = mv.StudentT.fit(x, margins=[sp.Normal, sp.Normal], how="MLE")
    assert model.maximum == "not proven"
    rho = model.param_cb("rho", method="lr")
    np.testing.assert_allclose(
        model.kendall_tau_cb(method="lr"),
        2 / np.pi * np.arcsin(rho),
        atol=1e-5,
    )
    lo, hi = model.spearman_rho_cb(method="lr")
    assert lo < model.spearman_rho() < hi


@pytest.fixture(scope="module")
def exponential_pairs():
    rng = np.random.default_rng(7)
    x = np.column_stack(
        [rng.exponential(1 / 0.2, 30), rng.exponential(1 / 0.5, 30)]
    )
    c = np.zeros(x.shape, int)
    # Right-censor each series at a fixed time
    for j, at in enumerate((8.0, 3.0)):
        c[x[:, j] > at, j] = 1
        x[x[:, j] > at, j] = at
    return x, c


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_joint_sf_of_independent_exponentials(exponential_pairs, bound):
    x, c = exponential_pairs
    # (with no copula parameter, IFM's estimate is the joint maximum)
    model = mv.Independence.fit(
        x, c=c, margins=[sp.Exponential, sp.Exponential]
    )
    r = (c == 0).sum(axis=0).astype(float)
    T = x.sum(axis=0)
    point = np.array([2.0, 1.0])

    def ll(lam):
        return float(np.sum(r * np.log(lam) - lam * T))

    lam_hat = r / T
    psi_hat = float(point @ lam_hat)

    def profile(psi):
        # l_j = r_j / (T_j + mu x_j), with sum x_j l_j = psi
        def gap(mu):
            return float(point @ (r / (T + mu * point))) - psi

        bracket = -np.min(T / point) * (1 - 1e-15)
        mu = brentq(gap, bracket, 1e12, xtol=1e-15)
        return ll(r / (T + mu * point))

    def deviance(psi):
        return 2 * (ll(lam_hat) - profile(psi))

    # psi = -log S; S's lower bound is psi's upper
    side = {"two-sided": "two-sided", "lower": "upper", "upper": "lower"}
    want = np.exp(
        -np.array(
            _roots(deviance, psi_hat, 1e-8, 50 * psi_hat, 0.05, side[bound])
        )
    )[::-1]
    got = model.cb(point, method="lr", bound=bound)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_vine_parameter_is_the_gaussian_copula_parameter_by_invariance():
    # A vine of Gaussian pair-copulas is the Gaussian copula in partial
    # correlations: rho_0_1 and rho_1_2 are the same parameters in both,
    # so their profile intervals are the same (with known margins).
    rng = np.random.default_rng(16)
    R = np.array([[1, 0.6, 0.3], [0.6, 1, 0.5], [0.3, 0.5, 1]])
    z = rng.multivariate_normal(np.zeros(3), R, size=60) + 5
    margins = [sp.Normal.fit(z[:, j]) for j in range(3)]
    vine = mv.Vine.fit(
        z,
        margins=margins,
        order=[0, 1, 2],
        families=[[mv.Gaussian, mv.Gaussian], [mv.Gaussian]],
    )
    gaussian = mv.Gaussian.fit(z, margins=margins)
    for name in ("rho_0_1", "rho_1_2"):
        np.testing.assert_allclose(
            vine.param_cb(name, method="lr"),
            gaussian.param_cb(name, method="lr"),
            atol=1e-5,
        )


def test_a_parameter_on_its_bound_has_the_bound_as_its_end():
    # AMH's theta is at most 1; data with Kendall's tau beyond the
    # family's 1/3 put the estimate there. The deviance is below the
    # critical value up to the edge, so the upper end is 1 (the
    # profile's edge rule), and the lower end is a crossing below it.
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([20, 3]),
    ]
    x = mv.Clayton.from_params([4.0], margins).random(60, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mv.AMH.fit(x, margins=[sp.Weibull, sp.Weibull], how="MLE")
    assert model.params[0] == 1.0
    lo, hi = model.param_cb("theta", method="lr")
    assert hi == 1.0 and lo < 1.0


# -- refusals ---------------------------------------------------------------
def _refused(call, *phrases):
    with pytest.raises(ValueError) as info:
        call()
    message = str(info.value)
    assert "method" in message and "Use " in message
    for phrase in phrases:
        assert phrase in message, message


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.param_cb("theta", method="lr"),
        lambda m: m.cb([[5.0, 15.0]], method="lr"),
        lambda m: m.kendall_tau_cb(method="lr"),
        lambda m: m.spearman_rho_cb(method="lr"),
    ],
)
def test_an_ifm_fit_that_estimated_its_margins_refuses(call):
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([20, 3]),
    ]
    x = mv.Clayton.from_params([2.0], margins).random(80, random_state=0)
    model = mv.Clayton.fit(x, margins=[sp.Weibull, sp.Weibull])
    _refused(lambda: call(model), "IFM", "Joe 2005", "how='MLE'")


def test_the_refusals_name_why_and_what_to_use():
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([20, 3]),
    ]
    given = mv.Clayton.from_params([2.0], margins)
    x = given.random(80, random_state=0)
    _refused(lambda: given.param_cb("theta", method="lr"), "from_params")
    ranks = mv.Clayton.fit(x, margins=[sp.KaplanMeier, sp.KaplanMeier])
    _refused(
        lambda: ranks.param_cb("theta", method="lr"),
        "pseudo-likelihood",
        "Genest, Ghoudi and Rivest 1995",
        "method='bootstrap'",
    )
    _refused(lambda: ranks.cb([[5.0, 15.0]], method="lr"), "pseudo-likelihood")
    joint = mv.Clayton.fit(x, margins=[sp.Weibull, sp.Weibull], how="MLE")
    restored = mv.CopulaModel.from_dict(joint.to_dict())
    _refused(lambda: restored.param_cb("theta", method="lr"), "restored")
    # The alternative each names gives a bound
    ifm = mv.Clayton.fit(x, margins=[sp.Weibull, sp.Weibull])
    assert np.isfinite(ifm.param_cb("theta", method="wald")).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boot = ranks.param_cb(
            "theta", method="bootstrap", n_boot=10, random_state=0
        )
    assert np.isfinite(boot).all()


def test_a_model_pickles_after_a_likelihood_ratio_bound(bivariate_normal):
    import pickle

    bounds = bivariate_normal.param_cb("rho", method="lr")
    restored = pickle.loads(pickle.dumps(bivariate_normal))
    np.testing.assert_array_equal(
        restored.param_cb("rho", method="lr"), bounds
    )


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_joint_cdf_of_independent_exponentials(exponential_pairs, bound):
    # F = (1 - exp(-l1 x1)) (1 - exp(-l2 x2)); for a given F, l2 follows
    # from l1, and the profile is the maximum over l1 alone.
    from scipy.optimize import minimize_scalar

    x, c = exponential_pairs
    model = mv.Independence.fit(
        x, c=c, margins=[sp.Exponential, sp.Exponential]
    )
    r = (c == 0).sum(axis=0).astype(float)
    T = x.sum(axis=0)
    x1, x2 = 2.0, 1.0

    def ll(l1, l2):
        return r[0] * np.log(l1) - l1 * T[0] + r[1] * np.log(l2) - l2 * T[1]

    l_hat = r / T
    F_hat = (1 - np.exp(-l_hat[0] * x1)) * (1 - np.exp(-l_hat[1] * x2))

    def profile(F):
        def neg(log_l1):
            g1 = -np.expm1(-np.exp(log_l1) * x1)
            l2 = -np.log1p(-F / g1) / x2
            return -ll(np.exp(log_l1), l2)

        low = np.log(-np.log1p(-F) / x1) + 1e-12
        found = minimize_scalar(
            neg,
            bounds=(low, low + 12),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return -found.fun

    def deviance(F):
        return 2 * (ll(*l_hat) - profile(F))

    want = _roots(deviance, F_hat, 1e-9, 1 - 1e-9, 0.05, bound)
    got = model.cb([x1, x2], on="ff", method="lr", bound=bound)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_a_non_finite_point_is_missing_there_only(bivariate_normal):
    x = np.array([[np.nan, 20.0], [10.0, 20.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = bivariate_normal.cb(x, method="lr")
    assert np.isnan(got[0]).all()
    np.testing.assert_array_equal(
        got[1], bivariate_normal.cb(x[1], method="lr")
    )


def test_three_series_profile_stays_among_correlation_matrices():
    # Near-singular data in a small sample: the profile is of the
    # family's own likelihood, infinite where the correlation matrix is
    # not positive definite, so each end is a crossing inside (-1, 1).
    rng = np.random.default_rng(3)
    R = np.array([[1, 0.95, 0.9], [0.95, 1, 0.95], [0.9, 0.95, 1]])
    z = rng.multivariate_normal(np.zeros(3), R, size=8) + 5
    margins = [sp.Normal.fit(z[:, j]) for j in range(3)]
    model = mv.Gaussian.fit(z, margins=margins)
    for i, name in enumerate(model.parameter_names):
        lo, hi = model.param_cb(name, method="lr")
        assert -1 < lo < model.params[i] < hi < 1, (name, lo, hi)
    # its joint sf, profiled on the margins' and the copula's parameters
    sf = model.sf([[5.0, 5.0, 5.0]])
    lo, hi = model.cb([[5.0, 5.0, 5.0]], method="lr")[0]
    assert 0 < lo < sf[0] < hi < 1


def test_a_rotated_measure_takes_the_parameter_s_ends_in_turn():
    # Rotated by 90 degrees, tau falls as theta rises: the lower end of
    # tau is the upper end of theta carried through.
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([20, 3]),
    ]
    rotated = mv.Clayton.rotated(90)
    x = rotated.from_params([2.0], margins).random(80, random_state=1)
    model = rotated.fit(x, margins=[sp.Weibull, sp.Weibull], how="MLE")
    lo, hi = model.param_cb("theta", method="lr")
    tau = model.kendall_tau_cb(method="lr")
    np.testing.assert_allclose(
        tau,
        [model.copula.kendall_tau(hi), model.copula.kendall_tau(lo)],
        rtol=1e-12,
    )
    # (one side at alpha is an end of the two-sided interval at 2 alpha)
    np.testing.assert_allclose(
        model.kendall_tau_cb(bound="lower", method="lr"),
        model.kendall_tau_cb(alpha_ci=0.1, method="lr")[0],
        rtol=1e-12,
    )
