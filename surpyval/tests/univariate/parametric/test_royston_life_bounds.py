"""The bounds of a Royston-Parmar spline on its quantiles, mean and
coefficients, against the distributions it is with one term (#1602)."""

import numpy as np
import pytest

import surpyval as sp

SAME = {
    "hazard": sp.Weibull,
    "odds": sp.LogLogistic,
    "normal": sp.LogNormal,
}


def _data():
    x = 10 * np.random.default_rng([1602, 32]).weibull(1.6, 60)
    return np.minimum(x, 12.0), (x > 12).astype(int)


@pytest.fixture(scope="module", params=SAME)
def pair(request):
    x, c = _data()
    spline = sp.RoystonParmar.fit(x, c=c, df=1, scale=request.param)
    return spline, SAME[request.param].fit(x, c=c)


@pytest.fixture(scope="module")
def curved():
    x, c = _data()
    return sp.RoystonParmar.fit(x, c=c, df=3)


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_a_straight_spline_has_its_distribution_s_bounds(pair, method):
    spline, same = pair
    how = {"alpha_ci": 0.1, "method": method}
    got = spline.quantile_cb([0.1, 0.5, 0.9], **how)
    want = same.quantile_cb([0.1, 0.5, 0.9], **how)
    assert got == pytest.approx(want, rel=2e-5)
    assert spline.mean_cb(**how) == pytest.approx(same.mean_cb(**how), 2e-5)
    lower = {"alpha_ci": 0.05, "bound": "lower", "method": method}
    got = spline.quantile_cb(0.1, **lower)
    assert got == pytest.approx(same.quantile_cb(0.1, **lower), rel=2e-5)


def test_a_straight_spline_s_slope_is_the_shape(pair):
    spline, same = pair
    name = same.parameter_names[1]
    want = same.param_cb(name, alpha_ci=0.1, method="lr")
    if name == "sigma":  # (the slope is 1 / sigma)
        want = 1 / want[::-1]
    got = spline.param_cb("gamma_1", alpha_ci=0.1, method="lr")
    assert got == pytest.approx(want, rel=2e-5)
    one = spline.param_cb("gamma_1", 0.05, "upper", "lr")
    assert one == pytest.approx(want[1:], rel=2e-5)
    # The Wald bounds are the estimate's, a normal quantile of its standard
    # error either side.
    reach = 1.6448536269514722 * spline.standard_errors()[1]
    got = spline.param_cb("gamma_1", alpha_ci=0.1)
    assert got == pytest.approx(spline.params[1] + reach * np.array([-1, 1]))


def test_ratio_quantile_bounds_invert_the_survival_s(curved):
    how = {"alpha_ci": 0.1, "method": "lr"}
    for p in (0.1, 0.5):
        for end, column in zip(curved.quantile_cb(p, **how), (0, 1)):
            sf = curved.cb(end, **how)
            assert sf[column] == pytest.approx(1 - p, rel=1e-4)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bootstrap_bounds_are_the_refits_own(curved):
    # With 19 refits a two-sided 90% interval runs from the least to the
    # greatest of them.
    from surpyval.univariate.parametric._royston_bounds import refit_bounds

    how = {"method": "bootstrap", "n_boot": 19, "random_state": 3}
    fits = refit_bounds(curved).refits(19, 3).fits
    for value, bound in (
        (lambda m: m.qf(0.1), lambda **k: curved.quantile_cb(0.1, **k)),
        (lambda m: m.mean(), lambda **k: curved.mean_cb(**k)),
        (lambda m: m.params[2], lambda **k: curved.param_cb("gamma_2", **k)),
    ):
        each = [float(value(m)) for m in fits]
        got = bound(alpha_ci=0.1, **how)
        assert got == pytest.approx([min(each), max(each)], rel=1e-9)


def test_the_ends_and_what_is_refused(curved):
    with pytest.warns(UserWarning, match="outside"):
        assert np.isnan(curved.quantile_cb([0.0, 1.0, 10.0])).all()
    with pytest.raises(ValueError, match="gamma_0"):
        curved.param_cb("beta")
    again = sp.from_dict(curved.to_dict())
    assert again.mean_cb() == pytest.approx(curved.mean_cb(), rel=1e-9)
    with pytest.raises(ValueError, match="refit it"):
        again.mean_cb(method="lr")
    with pytest.raises(ValueError, match="refit it"):
        again.quantile_cb(0.1, method="bootstrap")


def test_an_infinite_mean_has_a_lower_bound():
    # On the odds scale the mean is infinite at a slope of 1 or less.
    u = np.random.default_rng([1602, 34]).random(40)
    x = 10 * (u / (1 - u)) ** 1.1
    model = sp.RoystonParmar.fit(x, df=1, scale="odds")
    same = sp.LogLogistic.fit(x)
    assert model.mean() == np.inf
    with pytest.warns(UserWarning, match="infinite"):
        assert np.isnan(model.mean_cb()).all()
    lower, upper = model.mean_cb(method="lr")
    assert upper == np.inf
    assert lower == pytest.approx(same.mean_cb(method="lr")[0], rel=1e-4)
