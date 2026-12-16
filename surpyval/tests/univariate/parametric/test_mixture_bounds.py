"""The likelihood-ratio and bootstrap bounds of a MixtureModel (#1633),
each checked against its definition.

- A one-component mixture is the distribution itself: its profile
  likelihood-ratio and case-bootstrap bounds are the distribution's
  (``Parametric``'s, from the same likelihood and the same resamples).
- On two components, the profile deviance at each likelihood-ratio bound
  on a parameter is the chi-squared critical value, found by an
  independent constrained minimisation (a minimiser can only overstate a
  profile deviance, so a value at the critical value from a good start
  confirms the crossing).
- A weight's bound, found as the extreme of its logit over the region,
  is the profile bound on the log-ratio mapped through ``expit`` (the
  likelihood-ratio interval is invariant to a monotone reparameterisation:
  Pawitan 2001, section 2.3).
- A refit's components are put in the fit's order (label switching:
  McLachlan & Peel 2000, section 2.16).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.parametric._mixture_bounds import _region, align

X1 = np.array([12, 25, 31, 40, 48, 60, 66, 75, 90, 110, 130, 150.0])
C1 = np.r_[np.zeros(10, int), 1, 1]
X2 = np.array([1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19.0])
CRIT = chi2.ppf(0.95, 1)


@pytest.fixture(scope="module")
def one():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mix = sp.MixtureModel.fit(X1, C1, dist=sp.Weibull, m=1)
        return mix, sp.Weibull.fit(X1, C1)


@pytest.fixture(scope="module")
def two():
    return sp.MixtureModel.fit(X2, dist=sp.Weibull, m=2)


def test_one_component_lr_is_the_distributions(one):
    mix, dist = one
    for name, own in (("alpha_0", "alpha"), ("beta_0", "beta")):
        for bound in ("two-sided", "lower", "upper"):
            np.testing.assert_allclose(
                mix.param_cb(name, method="lr", bound=bound),
                np.atleast_1d(dist.param_cb(own, method="lr", bound=bound)),
                rtol=1e-6,
            )
    x = [30.0, 100.0]
    for on in ("sf", "ff", "Hf", "hf", "df"):
        np.testing.assert_allclose(
            mix.cb(x, on=on, method="lr"),
            dist.cb(x, on=on, method="lr"),
            rtol=1e-6,
        )
    np.testing.assert_allclose(
        mix.cb(x, bound="lower", method="lr"),
        dist.cb(x, bound="lower", method="lr"),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        mix.quantile_cb([0.1, 0.5], method="lr"),
        dist.quantile_cb([0.1, 0.5], method="lr"),
        rtol=1e-6,
    )


def test_one_component_bootstrap_is_the_distributions(one):
    # The same units in the same rows, drawn by the same stream: each
    # refit is the distribution's maximum on the same resample.
    mix, dist = one
    np.testing.assert_array_equal(mix.data.x, dist.data["x"])
    for kind in ("bootstrap", "bca"):
        np.testing.assert_allclose(
            mix.param_cb("alpha_0", method=kind, n_boot=40, random_state=3),
            dist.param_cb("alpha", method=kind, n_boot=40, random_state=3),
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        mix.cb([30.0, 100.0], method="bootstrap", n_boot=40, random_state=3),
        dist.cb([30.0, 100.0], method="bootstrap", n_boot=40, random_state=3),
        rtol=1e-5,
    )


def _profile_deviance(mix, idx, value, starts):
    """The profile deviance with coordinate ``idx`` (of ``[*params,
    log(w_0 / w_1)]``) held at ``value``, minimised by Nelder-Mead from
    each of ``starts``."""
    best = mix.neg_ll()
    free = [i for i in range(5) if i != idx]

    def nll(u):
        th = np.empty(5)
        th[free], th[idx] = u, value
        if np.any(th[:4] <= 0):
            return 1e10
        w = expit(np.array([th[4], -th[4]]))
        return float(mix.neg_ll_of(w, th[:4].reshape(2, 2)))

    out = np.inf
    for start in starts:
        res = minimize(
            nll,
            np.asarray(start, dtype=float)[free],
            method="Nelder-Mead",
            options=dict(maxiter=40000, maxfev=40000, xatol=1e-11),
        )
        out = min(out, 2.0 * (res.fun - best))
    return out


def test_two_components_lr_bounds_are_on_the_critical_value(two):
    theta = np.r_[two.params.ravel(), np.log(two.w[0] / two.w[1])]
    swapped = np.r_[two.params[1], two.params[0], -theta[4]]
    starts = [theta, swapped]
    for idx, name in enumerate(["alpha_0", "beta_0", "alpha_1", "beta_1"]):
        lo, hi = two.param_cb(name, method="lr")
        assert lo < theta[idx] < hi
        for value in (lo, hi):
            extra = []
            if name == "beta_1" and value == hi:
                # The profile there is on a second branch, which a
                # continuation along beta_1 reaches (at beta_1 30.87)
                extra = [[8.904, 1.5215, 17.374, value, 1.3688]]
            dev = _profile_deviance(two, idx, value, starts + extra)
            assert dev == pytest.approx(CRIT, abs=1e-6), (name, value)


def test_a_weight_is_its_log_ratio_mapped(two):
    by_logit = expit(
        profile_bounds(_region(two), "log_w_0", 0.05, "two-sided")
    )
    np.testing.assert_allclose(
        two.param_cb("w_0", method="lr"), by_logit, rtol=1e-6
    )
    # w_1 = 1 - w_0
    np.testing.assert_allclose(
        two.param_cb("w_1", method="lr"), 1 - by_logit[::-1], rtol=1e-6
    )


def test_lr_sides_and_functions(two):
    lo = two.param_cb("alpha_1", method="lr", bound="lower")
    lo2, hi2 = two.param_cb("alpha_1", method="lr", alpha_ci=0.1)
    # one side at alpha is the two-sided bound at 2 alpha
    assert lo[0] == pytest.approx(lo2, rel=1e-6)
    band = two.cb([5.0, 15.0], method="lr")
    assert np.all(band[:, 0] < two.sf([5.0, 15.0]))
    assert np.all(two.sf([5.0, 15.0]) < band[:, 1])
    np.testing.assert_allclose(
        two.cb([5.0, 15.0], on="ff", method="lr"), 1 - band[:, ::-1]
    )
    q = two.quantile_cb([0.1], method="lr")
    assert q[0, 0] < two.qf(0.1) < q[0, 1]


def test_refits_are_put_in_the_fits_order(two):
    cls = type(two)
    same = cls.from_params(two.dist, two.params * 1.01, two.w)
    swapped = cls.from_params(two.dist, two.params[::-1] * 1.01, two.w[::-1])
    for refit in (same, swapped):
        refit.maximum = "verified"
        out = align(two, refit)
        np.testing.assert_allclose(out.params, two.params * 1.01)
        np.testing.assert_allclose(out.w, two.w)
        assert out.maximum == "verified"


def test_bootstrap_bounds_hold_the_estimate_and_repeat(two):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = two.param_cb(
            "alpha_1", method="bootstrap", n_boot=30, random_state=5
        )
        b = two.param_cb(
            "alpha_1", method="bootstrap", n_boot=30, random_state=5
        )
        lower = two.param_cb(
            "alpha_1",
            method="bootstrap",
            bound="lower",
            alpha_ci=0.025,
            n_boot=30,
            random_state=5,
        )
    np.testing.assert_array_equal(a, b)
    assert lower[0] == a[0]
    assert a[0] < two.params[1, 0] < a[1]


def test_refusals_say_why_and_what_to_do(two):
    restored = sp.MixtureModel.from_dict(two.to_dict())
    for method in ("lr", "bootstrap"):
        with pytest.raises(ValueError, match="needs a mixture fitted to data"):
            restored.param_cb("alpha_0", method=method)
    with pytest.raises(ValueError, match="no exact bound"):
        two.cb([5.0], method="exact")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point_mass = sp.MixtureModel.fit(
            np.r_[np.full(10, 3.0), X2[10:]], dist=sp.Weibull, m=2
        )
    assert point_mass.maximum == "no finite maximum"
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="finite maximum.*smaller m"):
            point_mass.cb([5.0], method=method)


def test_a_one_sided_bootstrap_sf_bound_is_the_hf_bound_mapped(two):
    # sf = exp(-Hf) falls as Hf rises: the lower bound on sf is the upper
    # one on Hf, and each side at alpha is the two-sided end at 2 alpha.
    kw = dict(n_boot=30, random_state=2)
    x = [5.0, 15.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind in ("bootstrap", "bca"):
            lower = two.cb(x, bound="lower", method=kind, **kw)
            upper_h = two.cb(x, on="Hf", bound="upper", method=kind, **kw)
            np.testing.assert_allclose(lower, np.exp(-upper_h))
            both = two.cb(x, alpha_ci=0.1, method=kind, **kw)
            np.testing.assert_allclose(lower, both[:, 0])
