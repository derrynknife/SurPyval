"""Bounds of a promotion-time cure regression whose data show no plateau, so
that ``theta`` runs off and the share that never fails is as good as 0.

Some units never fail at any parameters, so the mean life is infinite, and so
are its bounds; they were those of an integral that did not see the share.
And a parameter's likelihood-ratio bound is where its profile, the best over
every ``theta``, crosses the critical value; the search stayed where the fit
is, at a ``theta`` without end, though a ``theta`` of a few units does better
away from the estimate."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp

X = [1.0, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9]
Z = [[0], [1]] * 6
LEFT = [0, 0, -1, 0, 0, -1] * 2
BASELINES = {"LogLogistic": None, "Weibull": LEFT, "Exponential": LEFT}


@pytest.fixture(scope="module", params=list(BASELINES))
def fitted(request):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = sp.PromotionTimeCure(getattr(sp, request.param))
        return fitter.fit(X, Z=Z, c=BASELINES[request.param])


@pytest.mark.parametrize("alpha", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_the_bounds_of_an_infinite_mean_are_infinite(fitted, bound, alpha):
    assert fitted.params[list(fitted.parameter_names).index("theta")] > 1e6
    assert np.isinf(fitted.mean([0]))
    for rows in ([[0]], Z[:2]):
        got = fitted.mean_cb(rows, alpha_ci=alpha, bound=bound, method="lr")
        assert np.all(np.isposinf(got))


def test_the_other_methods_say_so_too(fitted):
    for method in ("bootstrap", "bca"):
        got = fitted.mean_cb(
            [0], method=method, n_boot=20, random_state=1, alpha_ci=0.2
        )
        assert np.all(np.isposinf(got))
    with warnings.catch_warnings():
        # (the fit has no maximum, and so no covariance)
        warnings.simplefilter("ignore")
        assert not np.any(np.isfinite(fitted.mean_cb([0])))
    # (the mean up to a time is finite)
    assert 0 < fitted.rmst(9.0, [0])["rmst"] < 9


def test_a_good_fit_with_a_share_too_small_to_see():
    """The Wald bounds were [6.53, 12.80], on a fit verified to be the
    best (#2526)."""
    x = [8.4, 10.7, 7.9, 5.1, 4.2, 5.9, 8.0, 2.9, 16.2, 2.8, 6.7, 2.2]
    rows = [[0], [0], [0], [0], [1], [1], [0], [1], [0], [1], [1], [1]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.PromotionTimeCure(sp.LogNormal).fit(
            x, Z=rows, c=[0] * 5 + [1] + [0] * 6
        )
        assert model.maximum == "verified"
        assert np.isinf(model.mean([0]))
        for method in ("wald", "lr"):
            assert np.all(np.isposinf(model.mean_cb([0], method=method)))


def _profile(model, shape):
    """The deviance of the best parameters with ``shape`` held, searched from
    many places: ``theta`` from 4 to 1e10 and the time scale that goes with
    it."""
    data, neg_ll = model.data, model.model.neg_ll

    def deviance(q):
        # (q: log theta, the log of what theta F0 is at 4, the coefficient)
        if abs(q[0]) > 25:  # (past there the time scale leaves the doubles)
            return 1e6
        alpha = 4.0 * np.exp((q[0] - q[1]) / shape)
        with np.errstate(all="ignore"):
            nll = neg_ll(data, alpha, shape, np.exp(q[0]), q[2])
        d = 2 * (float(nll) - float(model.neg_ll()))
        return d if np.isfinite(d) else 1e6

    best = np.inf
    for log_theta in (1.5, 4.0, 14.0, 23.0):
        q = np.array([log_theta, 0.0, -0.2])
        for _ in range(2):
            found = minimize(
                deviance,
                q,
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 600},
            )
            q = found.x
        best = min(best, found.fun)
    return best


@pytest.mark.parametrize("alpha", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("fitted", ["LogLogistic", "Weibull"], indirect=True)
def test_the_shape_is_bounded_where_its_profile_crosses(fitted, alpha):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ends = fitted.param_cb("beta", alpha_ci=alpha, method="lr")
    crit = chi2.ppf(1 - alpha, 1)
    assert ends[0] < fitted.params[1] < ends[1]
    # (at 99% the log-logistic's lower end is left open, which it says)
    assert (ends[0] == 0) == bool(said)
    for end in ends[ends > 0]:
        np.testing.assert_allclose(_profile(fitted, end), crit, rtol=1e-4)


def test_the_short_bound_of_twelve_rows():
    """It was 3.164, where the deviance is 2.54 of the 3.84 allowed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.PromotionTimeCure(sp.LogLogistic).fit(X, Z=Z)
    ends = model.param_cb("beta", method="lr")
    np.testing.assert_allclose(ends, [1.263234, 3.496482], rtol=1e-5)
    np.testing.assert_allclose(
        model.param_cb("beta", method="lr", alpha_ci=0.025, bound="upper"),
        ends[1],
        rtol=1e-9,
    )


def test_a_fit_with_a_plateau_is_searched_as_it_was():
    rng = np.random.default_rng(1)
    x, c = 10 * rng.weibull(1.7, 40), np.zeros(40, dtype=int)
    x[:10], c[:10] = 60.0, 1
    rows = np.arange(40.0)[:, None] % 2
    model = sp.PromotionTimeCure(sp.Weibull).fit(x, Z=rows, c=c)
    from surpyval.univariate.regression._likelihood_ratio import lr_search

    search = lr_search(model, reported=True)
    for idx in range(4):
        at = np.asarray(model.params, dtype=float)
        assert model.model.dist._lr_profile_starts(search, at, idx) == []
