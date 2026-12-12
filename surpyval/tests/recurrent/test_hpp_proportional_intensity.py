import numpy as np
import pytest

from surpyval.recurrent import ProportionalIntensityHPP
from surpyval.utils.recurrent_utils import handle_xicn

# Shared single-covariate design used across the censoring cases below.
Z = np.array([[0.1], [0.1], [0.5], [0.5], [0.9], [0.9]])
I = np.array([1, 1, 2, 2, 3, 3])


def test_left_censored_likelihood_evaluates():
    # Regression test: Z_left was only bound in the no-censoring else branch,
    # so any left-censored data raised a NameError inside the likelihood.
    x = np.array([5.0, 8.0, 6.0, 10.0, 7.0, 9.0])
    c = np.array([-1, 0, -1, 0, -1, 0])
    n = np.array([2, 1, 3, 1, 1, 1])
    data = handle_xicn(x, I, c, n, Z=Z, as_recurrent_data=True)
    negll = ProportionalIntensityHPP.create_negll_func(data)
    assert np.isfinite(negll(np.array([0.5, 0.2])))


def test_interval_censored_likelihood_evaluates():
    # Regression test: Z_i had the same scoping bug for interval-censored data.
    x = np.array(
        [
            [5.0, 5.0],
            [5.0, 9.0],
            [6.0, 6.0],
            [6.0, 11.0],
            [7.0, 7.0],
            [7.0, 12.0],
        ]
    )
    c = np.array([0, 2, 0, 2, 0, 2])
    n = np.array([1, 2, 1, 3, 1, 2])
    data = handle_xicn(x, I, c, n, Z=Z, as_recurrent_data=True)
    negll = ProportionalIntensityHPP.create_negll_func(data)
    assert np.isfinite(negll(np.array([0.5, 0.2])))


def test_left_censored_fit_succeeds():
    x = np.array([5.0, 8.0, 6.0, 10.0, 7.0, 9.0])
    c = np.array([-1, 0, -1, 0, -1, 0])
    n = np.array([2, 1, 3, 1, 1, 1])
    model = ProportionalIntensityHPP.fit(x, Z, i=I, c=c, n=n)
    assert model.res.success
    assert np.all(np.isfinite(model.params))
    assert np.all(np.isfinite(model.coeffs))


def test_interval_censored_fit_succeeds():
    x = np.array(
        [
            [5.0, 5.0],
            [5.0, 9.0],
            [6.0, 6.0],
            [6.0, 11.0],
            [7.0, 7.0],
            [7.0, 12.0],
        ]
    )
    c = np.array([0, 2, 0, 2, 0, 2])
    n = np.array([1, 2, 1, 3, 1, 2])
    model = ProportionalIntensityHPP.fit(x, Z, i=I, c=c, n=n)
    assert model.res.success
    assert np.all(np.isfinite(model.params))
    assert np.all(np.isfinite(model.coeffs))


def test_right_censored_fit_still_works():
    # The previously working observed/right-censored path must be unaffected.
    x = np.array([5.0, 8.0, 6.0, 10.0])
    i = np.array([1, 1, 2, 2])
    c = np.array([0, 1, 0, 1])
    Z_rc = np.array([[0.1], [0.1], [0.5], [0.5]])
    model = ProportionalIntensityHPP.fit(x, Z_rc, i=i, c=c)
    assert model.res.success
    assert np.all(np.isfinite(model.params))


# -- the parametric bootstrap (#1730) -------------------------------------
#
# Each item's window simulated again from its own intensity, lambda
# exp(z'beta), to its close: under the HPP fit an item's count is Poisson
# with mean lambda exp(z'beta) T. Checked by the Dvoretzky-Kiefer-
# Wolfowitz bound (Massart 1990) at 1e-6; seed and sizes fixed first.


def _two_systems():
    from surpyval.recurrent import ProportionalIntensityHPP

    rng = np.random.default_rng(3)
    a = np.cumsum(rng.exponential(5, 12))
    b = np.cumsum(rng.exponential(2.5, 25))
    x = np.r_[a, 70, b, 65]
    Z = [[0.0]] * 13 + [[1.0]] * 26
    i = [1] * 13 + [2] * 26
    c = [0] * 12 + [1] + [0] * 25 + [1]
    return ProportionalIntensityHPP.fit(x, Z, i, c)


def test_parametric_bootstrap_counts_are_poisson_at_each_intensity():
    from scipy import stats

    from surpyval.recurrent.regression import _bounds

    model = _two_systems()
    lam, beta = float(model.params[0]), float(model.coeffs[0])
    sim = _bounds.simulation(model)
    rng = np.random.default_rng(20261212)
    counts = {0: [], 1: []}
    for _ in range(4000):
        data = sim.draw(rng)
        i, c = np.asarray(data.i), np.asarray(data.c)
        Z = np.asarray(data.Z, dtype=float)
        for k in (0, 1):
            assert np.all(Z[i == k] == k)
            counts[k].append(int(np.sum((i == k) & (c == 0))))
    half = np.sqrt(np.log(2.0 / 1e-6) / (2.0 * 4000))
    for k, mean in ((0, lam * 70.0), (1, lam * np.exp(beta) * 65.0)):
        grid = np.arange(0, 80)
        exact = stats.poisson.cdf(grid, mean)
        ecdf = np.searchsorted(np.sort(counts[k]), grid, side="right") / 4000
        assert np.max(np.abs(ecdf - exact)) <= half


def test_parametric_bootstrap_bounds_and_one_system():
    from surpyval.recurrent import ProportionalIntensityHPP

    model = _two_systems()
    kw = {"method": "parametric_bootstrap", "n_boot": 100, "random_state": 1}
    for k, name in enumerate(model.parameter_names):
        lo, hi = model.param_cb(name, **kw)
        assert lo <= np.r_[model.params, model.coeffs][k] <= hi
    lo, hi = model.cif_cb(30.0, [1.0], **kw)
    assert lo <= float(model.cif(30.0, [1.0])) <= hi
    rng = np.random.default_rng(3)
    a = np.cumsum(rng.exponential(5, 12))
    with pytest.warns(UserWarning):
        one = ProportionalIntensityHPP.fit(
            np.r_[a, 70], [[1.0]] * 13, [1] * 13, [0] * 12 + [1]
        )
    with pytest.raises(ValueError, match="one system") as e:
        one.param_cb("lambda", method="bootstrap")
    assert "method='parametric_bootstrap'" in str(e.value)
    lo, hi = one.param_cb("lambda", **kw)
    assert lo <= one.params[0] <= hi
