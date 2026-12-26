"""A mixture's bounds on its conditional survival and its mean, against
answers worked out here (#1602)."""

import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.tests._ratio_reference import furthest

CRIT = chi2.ppf(0.9, 1)


def _data():
    """A third of the units fail early; the rest wear out about 40."""
    rng = np.random.default_rng([1602, 31])
    early = rng.random(120) < 0.35
    x = np.where(early, 4 * rng.weibull(1.5, 120), 40 * rng.weibull(4, 120))
    return np.minimum(x, 45.0), (x > 45).astype(int)


def _split(v):
    """The weight of the first component and the two's hazards."""
    return 1 / (1 + np.exp(-v[4])), v[:2], v[2:4]


def _log_parts(v, t):
    w, (a, b), (e, s) = _split(v)
    H = np.array([(t / a) ** b, (t / e) ** s])
    h = np.array([b / a * (t / a) ** (b - 1), s / e * (t / e) ** (s - 1)])
    return np.array([w, 1 - w]) @ np.exp(-H), np.array([w, 1 - w]) @ (
        h * np.exp(-H)
    )


def _neg_ll(v):
    x, c = _data()
    S, f = _log_parts(v, x)
    return -np.sum(np.log(np.where(c == 0, f, S)))


def _mean(v):
    w, (a, b), (e, s) = _split(v)
    return w * a * gamma(1 + 1 / b) + (1 - w) * e * gamma(1 + 1 / s)


def _between(v, given=10.0, more=20.0):
    """The cumulative hazard from an age of 10 to one of 30."""
    ends = [_log_parts(v, np.array([t]))[0] for t in (given, given + more)]
    return float(np.log(ends[0][0] / ends[1][0]))


@pytest.fixture(scope="module")
def mixture():
    x, c = _data()
    return sp.MixtureModel.fit(x, c=c, dist=sp.Weibull, m=2)


def _at(model):
    return np.r_[np.ravel(model.params), np.log(model.w[0] / model.w[1])]


BOUNDS = {
    "between": (_between, lambda m, **k: m.cs_cb(20.0, 10.0, on="Hf", **k)),
    "mean": (_mean, lambda m, **k: m.mean_cb(**k)),
}


@pytest.mark.parametrize("name", BOUNDS)
def test_lr_bound_is_the_region_s_extreme(mixture, name):
    function, bound = BOUNDS[name]
    at = _at(mixture)
    assert _neg_ll(at) == pytest.approx(mixture.neg_ll(), rel=1e-9)
    got = bound(mixture, alpha_ci=0.1, method="lr")
    for end, side in zip(got, (-1, 1)):
        want = furthest(
            _neg_ll,
            at,
            [(0, None)] * 4 + [(None, None)],
            lambda v: np.log(function(v)),
            CRIT,
            side,
        )
        assert end == pytest.approx(np.exp(want), rel=1e-4)


@pytest.mark.parametrize("name", BOUNDS)
def test_wald_bound_is_the_delta_method(mixture, name):
    function, bound = BOUNDS[name]
    # The covariance of the parameters and the weights, the first weight's
    # log-odds in place of the two.
    at, w = _at(mixture), mixture.w[0]
    to = np.zeros((5, 6))
    to[:4, :4] = np.eye(4)
    to[4, 4] = 1 / (w * (1 - w))
    cov = to @ mixture.covariance() @ to.T
    slope = []
    for j in range(5):
        step = np.zeros(5)
        step[j] = 1e-5 * max(abs(at[j]), 1.0)
        up, down = np.log(function(at + step)), np.log(function(at - step))
        slope.append((up - down) / (2 * step[j]))
    se = np.sqrt(np.array(slope) @ cov @ np.array(slope))
    want = function(at) * np.exp(norm.ppf([0.05, 0.95]) * se)
    assert bound(mixture, alpha_ci=0.1) == pytest.approx(want, rel=1e-4)


def test_the_bounds_of_a_window_agree(mixture):
    H = mixture.cs_cb(20.0, 10.0, on="Hf")
    assert mixture.cs_cb(20.0, 10.0) == pytest.approx(np.exp(-H[::-1]))
    ff = mixture.cs_cb(20.0, 10.0, on="F")
    assert ff == pytest.approx(-np.expm1(-H))
    lower = mixture.cs_cb(20.0, 10.0, alpha_ci=0.025, bound="lower")
    assert lower == pytest.approx(np.exp(-H[1]))
    # From new, the window's survival is the survival, whose bounds are
    # formed on the same scale.
    for method in ("wald", "lr"):
        new = mixture.cs_cb([5.0, 30.0], 0.0, method=method)
        plain = mixture.cb([5.0, 30.0], method=method)
        assert new == pytest.approx(plain, rel=1e-4)
    assert mixture.cs_cb([5.0, 6.0], [1.0, 2.0]).shape == (2, 2)
    assert mixture.cs_cb(5.0, [1.0, 2.0, 3.0]).shape == (3, 2)
    assert mixture.cs_cb(0.0, 5.0).tolist() == [1.0, 1.0]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bootstrap_bounds_are_the_refits_own(mixture):
    # With 19 refits a two-sided 90% interval runs from the least to the
    # greatest of them.
    from surpyval.univariate.parametric._mixture_bounds import refit_bounds

    how = {"method": "bootstrap", "n_boot": 19, "random_state": 3}
    fits = refit_bounds(mixture).refits(19, 3).fits
    for value, bound in (
        (lambda m: m.mean(), lambda **k: mixture.mean_cb(**k)),
        (lambda m: m.cs(20, 10), lambda **k: mixture.cs_cb(20, 10, **k)),
    ):
        each = [float(value(m)) for m in fits]
        got = bound(alpha_ci=0.1, **how)
        assert got == pytest.approx([min(each), max(each)], rel=1e-9)


def test_a_mean_that_is_infinite_has_a_ratio_bound():
    # A log-logistic component with a shape near 1: the mean is infinite at
    # a shape of 1 or less, which the data allow.
    rng = np.random.default_rng([1602, 33])
    u = rng.random(150)
    x = np.where(rng.random(150) < 0.5, 2.0, 60.0) * (u / (1 - u)) ** 0.5
    x[:75] = np.sort(x)[:75]
    model = sp.MixtureModel.fit(x, dist=sp.LogLogistic, m=2)
    shape = model.params[:, 1].min()
    lower, upper = model.mean_cb(method="lr")
    assert shape > 1 and lower < model.mean() < upper


def test_a_restored_mixture_has_the_wald_bounds_alone(mixture):
    again = sp.MixtureModel.from_dict(mixture.to_dict())
    assert again.mean_cb() == pytest.approx(mixture.mean_cb(), rel=1e-9)
    for method in ("lr", "bootstrap"):
        with pytest.raises(ValueError, match="fit it to the data"):
            again.mean_cb(method=method)
        with pytest.raises(ValueError, match="fit it to the data"):
            again.cs_cb(5.0, 1.0, method=method)
