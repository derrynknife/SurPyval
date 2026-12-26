"""Bounds on a quantile that are read from those of a survival curve, and
bounds on the coefficients of models with no likelihood (#1602)."""

import numpy as np
import pytest

from surpyval import CoxAalen, CoxPH, FineGray
from surpyval.recurrent import AndersenGill, PrenticeWilliamsPeterson
from surpyval.utils.quantile_bounds import inverted_curve

pytestmark = pytest.mark.filterwarnings("ignore:.*bootstrap refits")


def _data(n=100, seed=1):
    rng = np.random.default_rng([1602, 41, seed])
    group = np.tile([0.0, 1.0], n // 2)
    age = rng.normal(size=n)
    x = rng.exponential(size=n) / ((0.5 + 0.5 * group) * np.exp(0.4 * age))
    end = rng.uniform(1, 4, n)
    c = (x > end).astype(int)
    return np.minimum(x, end), np.column_stack([group, age]), c


@pytest.fixture(scope="module")
def cox_aalen():
    x, Z, c = _data()
    return CoxAalen.fit(x, Z, c=c, additive=[0])


def test_cox_aalen_with_a_baseline_alone_has_cox_s_bounds():
    x, Z, c = _data()
    model = CoxAalen.fit(x, Z, c=c, additive=[])
    cox = CoxPH.fit(x, Z, c=c)
    rows = [[0.0, 0.0], [1.0, 0.5], [0.0, -1.0]]
    for how in (
        {"bound_type": "log-log"},
        {"bound_type": "log-log", "bound": "lower"},
        {"bound_type": "log"},
    ):
        got = model.quantile_cb([0.25, 0.5, 0.75], rows, **how)
        want = cox.quantile_cb([0.25, 0.5, 0.75], rows, **how)
        assert np.array_equal(got, want, equal_nan=True)


def test_cox_aalen_bounds_invert_the_curve_s(cox_aalen):
    row = [1.0, 0.3]
    lower, upper = cox_aalen.quantile_cb(0.5, row)
    times = cox_aalen.x
    band = cox_aalen.cb(times, row)
    assert lower == times[band[:, 0] <= 0.5][0]
    assert upper == times[band[:, 1] < 0.5][0]
    # (past the last failure the interval is open)
    assert np.isnan(cox_aalen.quantile_cb(0.99, row, bound="upper"))


def test_cox_aalen_bootstrap_is_the_refits_quantiles(cox_aalen):
    # With 19 refits a two-sided 90% interval runs from the least to the
    # greatest of them.
    from surpyval._bootstrap import bootstrap_draws

    rows = np.array([[0.0, 0.0], [1.0, 0.3]])
    fits = bootstrap_draws(
        cox_aalen._resampling(), lambda m: m.qf([0.3, 0.3], rows), 19, 5
    )
    got = cox_aalen.quantile_cb(
        0.3, rows, alpha_ci=0.1, method="bootstrap", n_boot=19, random_state=5
    )
    want = np.stack([fits.values.min(axis=0), fits.values.max(axis=0)], axis=1)
    assert got == pytest.approx(want)


def _fine_gray():
    x, Z, c = _data(n=200, seed=2)
    e = np.where(np.arange(200) % 3 == 0, "b", "a").astype(object)
    e[c == 1] = None
    return FineGray.fit(x, Z, e, event="a")


def _recurrent(fitter, **options):
    rng = np.random.default_rng([1602, 42])
    x, i, c, Z = [], [], [], []
    for item in range(50):
        rate = rng.gamma(2.0, 0.5) * np.exp(0.5 * (item % 2))
        times = np.cumsum(rng.exponential(1 / rate, 30))
        times = np.append(times[times < 3], 3.0)
        x, i = x + list(times), i + [item] * times.size
        c += [0] * (times.size - 1) + [1]
        Z += [[item % 2, rng.normal()]] * times.size
    return fitter.fit(x, Z, i=i, c=c, **options)


MODELS = {
    "Fine-Gray": _fine_gray,
    "Andersen-Gill": lambda: _recurrent(AndersenGill),
    "PWP": lambda: _recurrent(PrenticeWilliamsPeterson, max_events=3),
}


@pytest.fixture(scope="module", params=MODELS)
def model(request):
    return MODELS[request.param]()


def test_coefficient_bounds_are_the_summary_s(model):
    table = model.summary(alpha_ci=0.1)
    for k, name in enumerate(model.parameter_names):
        got = model.param_cb(name, alpha_ci=0.1)
        reach = 1.6448536269514722 * model.standard_errors()[k]
        want = model.params[k] + reach * np.array([-1, 1])
        assert got == pytest.approx(want, rel=1e-12)
        limits = table[["coef lower 90%", "coef upper 90%"]].to_numpy()
        assert got == pytest.approx(limits[k], rel=1e-12)
        one = model.param_cb(name, alpha_ci=0.05, bound="upper")
        assert one == pytest.approx(want[1:], rel=1e-12)


def test_coefficient_bootstrap_is_the_refits_own(model):
    how = {"n_boot": 19, "random_state": 7}
    got = model.param_cb("coef_1", alpha_ci=0.1, method="bootstrap", **how)
    fits = model._coefficient_refits.refits(19, 7).fits
    each = [float(f.params[1]) for f in fits]
    assert got == pytest.approx([min(each), max(each)])
    lower, upper = model.param_cb("coef_1", method="bca", **how)
    assert lower < model.params[1] < upper


def test_a_coefficient_s_ratio_bound_is_refused(model):
    with pytest.raises(ValueError, match="no chi-squared law"):
        model.param_cb("coef_0", method="lr")
    with pytest.raises(ValueError, match="coef_1"):
        model.param_cb("beta")
    again = type(model).from_dict(model.to_dict())
    assert again.param_cb("coef_0") == pytest.approx(model.param_cb("coef_0"))
    with pytest.raises(ValueError, match="from_dict"):
        again.param_cb("coef_0", method="bootstrap")


def test_a_smooth_curve_s_bounds_inverted():
    # A Weibull whose scale is between 5 and 20, and one with a floor.
    def weibull(t, side, alpha):
        return np.exp(-((t / (5.0 if side == "lower" else 20.0)) ** 2))

    p = np.array([0.1, 0.9, np.nan])
    middle = 10 * np.sqrt(-np.log1p(-p))
    got = inverted_curve(weibull, middle, p, 0.0, 10.0, 0.1, "two-sided")
    want = np.sqrt(-np.log1p(-p))[:, None] * [5.0, 20.0]
    assert got == pytest.approx(want, rel=1e-8, nan_ok=True)
    lower = inverted_curve(weibull, middle, p, 0.0, 10.0, 0.1, "lower")
    assert lower == pytest.approx(want[:, 0], rel=1e-8, nan_ok=True)

    def floored(t, side, alpha):
        S = weibull(t, side, alpha)
        return S if side == "lower" else 0.3 + 0.7 * S

    got = inverted_curve(floored, middle, p, 0.0, 10.0, 0.1, "two-sided")
    assert got[1, 0] == pytest.approx(want[1, 0]) and got[1, 1] == np.inf
    # (the survival itself stops above 1 - p: only a lower end)
    got = inverted_curve(
        floored, np.full(3, np.inf), p, 0.0, 10.0, 0.1, "two-sided"
    )
    assert got[:2, 0] == pytest.approx(want[:2, 0])
    assert np.isinf(got[:2, 1]).all() and np.isnan(got[2]).all()


def test_a_curve_on_the_whole_line_inverted():
    from scipy.stats import norm

    def normal(t, side, alpha):
        return float(norm.sf(t, -3.0 if side == "lower" else 4.0, 2.0))

    p = np.array([0.01, 0.5, 0.99])
    got = inverted_curve(
        normal, norm.ppf(p, 0.5, 2), p, -np.inf, 2.0, 0.1, "two-sided"
    )
    want = norm.ppf(p, 0, 2)[:, None] + [-3.0, 4.0]
    assert got == pytest.approx(want, rel=1e-7, abs=1e-7)
