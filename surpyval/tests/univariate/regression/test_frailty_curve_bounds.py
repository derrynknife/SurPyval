"""A shared-frailty model's bounds on its curves, its quantiles, the
survival beyond an age and Kendall's tau, against answers worked out here
(#1602)."""

import numpy as np
import pytest
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.tests._ratio_reference import furthest
from surpyval.univariate.regression.frailty._curve_bounds import far_lives
from surpyval.univariate.regression.frailty._frailty_bounds import cluster_rows
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _data(theta=0.5, groups=20, seed=1):
    rng = np.random.default_rng([1602, seed])
    g = np.repeat(np.arange(groups), 4)
    u = rng.gamma(1 / theta, theta, groups)[g]
    Z = rng.binomial(1, 0.5, (g.size, 1)).astype(float)
    H = rng.exponential(size=g.size) / (u * np.exp(0.5 * Z[:, 0]))
    x = 10 * np.sqrt(H)
    return np.minimum(x, 18), Z, (x > 18).astype(int), g


@pytest.fixture(scope="module")
def model():
    x, Z, c, g = _data()
    return sp.WeibullFrailty.fit(x, Z=Z, c=c, groups=g)


def _S(theta, t, z, frailty=None):
    """The marginal survival of a Weibull with a gamma frailty, written
    out, or that of a unit of a ``frailty``."""
    alpha, beta, b, var = theta
    s = np.exp(b * z) * (t / alpha) ** beta
    return np.exp(-frailty * s) if frailty else (1 + var * s) ** (-1 / var)


def _q(theta, p, z):
    alpha, beta, b, var = theta
    s = ((1 - p) ** -var - 1) / var
    return alpha * (s / np.exp(b * z)) ** (1 / beta)


def _neg_ll(x, Z, c, g):
    """The gamma-frailty Weibull likelihood in closed form (Klein 1992)."""

    def value(theta):
        from scipy.special import gammaln

        alpha, beta, b, var = theta
        s = np.exp(b * Z[:, 0]) * (x / alpha) ** beta
        log_h = np.log(beta / x) + np.log(s)
        ll = np.sum(log_h[c == 0])
        for k in np.unique(g):
            d, S = np.sum(c[g == k] == 0), np.sum(s[g == k])
            ll += gammaln(1 / var + d) - gammaln(1 / var)
            ll += d * np.log(var) - (1 / var + d) * np.log1p(var * S)
        return -ll

    return value


#: Each bound, as the model gives it, and as a function of the parameters
BOUNDS = {
    "sf": (lambda m, **k: m.cb(9.0, [1.0], **k), lambda v: _S(v, 9.0, 1)),
    "sf, frailty 2": (
        lambda m, **k: m.cb(9.0, [1.0], frailty=2.0, **k),
        lambda v: _S(v, 9.0, 1, 2.0),
    ),
    "hf": (
        lambda m, **k: m.cb(9.0, [0.0], on="hf", **k),
        lambda v: (v[1] / 9 * (9 / v[0]) ** v[1])
        / (1 + v[3] * (9 / v[0]) ** v[1]),
    ),
    "quantile": (
        lambda m, **k: m.quantile_cb(0.1, [1.0], **k),
        lambda v: _q(v, 0.1, 1),
    ),
    "cs": (
        lambda m, **k: m.cs_cb(4.0, 6.0, [1.0], **k),
        lambda v: _S(v, 10.0, 1) / _S(v, 6.0, 1),
    ),
    "tau": (
        lambda m, **k: m.kendall_tau_cb(**k),
        lambda v: v[3] / (v[3] + 2),
    ),
}
#: The scale each Wald bound is made on, and back
_LOG = (np.log, np.exp)
_LOG_LOG = (lambda v: np.log(-np.log(v)), lambda v: np.exp(-np.exp(v)))
SCALES = {
    "sf": _LOG_LOG,
    "sf, frailty 2": _LOG_LOG,
    "hf": _LOG,
    "quantile": _LOG,
    "cs": _LOG_LOG,
}


@pytest.mark.parametrize("name", BOUNDS)
def test_lr_bound_is_the_extreme_of_the_region(model, name):
    bound, function = BOUNDS[name]
    neg_ll = _neg_ll(*_data())
    assert neg_ll(model.params) == pytest.approx(model.neg_ll(), abs=1e-7)
    ranges = [(0, None), (0, None), (None, None), (0, None)]
    for alpha in (0.2, 0.05):
        got = bound(model, alpha_ci=alpha, method="lr")
        crit = chi2.ppf(1 - alpha, 1)
        for end, side in zip(got, (-1, 1)):
            want = furthest(
                neg_ll, model.params, ranges, function, crit, side, starts=2
            )
            assert end == pytest.approx(want, rel=2e-4)


@pytest.mark.parametrize("name", SCALES)
def test_wald_bound_is_the_delta_method(model, name):
    bound, function = BOUNDS[name]
    to, back = SCALES[name]
    at = np.asarray(model.params)
    slope = []
    for j in range(at.size):
        step = np.zeros(at.size)
        step[j] = 1e-5 * max(abs(at[j]), 1)
        up, down = to(function(at + step)), to(function(at - step))
        slope.append((up - down) / (2 * step[j]))
    se = np.sqrt(np.array(slope) @ model.covariance() @ np.array(slope))
    want = np.sort(back(to(function(at)) + norm.ppf([0.05, 0.95]) * se))
    got = bound(model, alpha_ci=0.1)
    assert got == pytest.approx(want, rel=1e-6)
    for side, end in zip(("lower", "upper"), want):
        one = bound(model, alpha_ci=0.05, bound=side)
        assert float(one) == pytest.approx(end, rel=1e-6)


def test_bootstrap_bound_is_the_percentile_of_the_refits(model):
    x, Z, c, g = _data()
    from surpyval._bootstrap import Resampling

    rng = np.random.default_rng(3)
    drawn = Resampling(np.ones(x.size), lambda r: r, units=g)
    refits = []
    for _ in range(39):
        rows, labels = cluster_rows(g, drawn.draw(rng).drawn)
        refits.append(
            sp.WeibullFrailty.fit(
                x[rows], Z=Z[rows], c=c[rows], groups=labels
            ).params
        )
    kwargs = {"method": "bootstrap", "n_boot": 39, "random_state": 3}
    for name, (bound, function) in BOUNDS.items():
        with np.errstate(all="ignore"):
            v = np.sort([function(np.maximum(p, 1e-12)) for p in refits])
        # (n + 1) p = 2 and 38 of the 39 sorted refits
        got = bound(model, alpha_ci=0.1, **kwargs)
        assert got == pytest.approx(v[[1, 37]], rel=1e-4, abs=1e-6), name


def test_the_curves_agree_with_each_other(model):
    t = [2.0, 9.0]
    for method in ("wald", "lr"):
        H = model.cb(t, [1.0], on="Hf", method=method)
        S = model.cb(t, [1.0], method=method)
        F = model.cb(t, [1.0], on="ff", method=method)
        np.testing.assert_allclose(S, np.exp(-H[:, ::-1]), rtol=1e-10)
        np.testing.assert_allclose(F, 1 - S[:, ::-1], rtol=1e-8)
        # from new, the survival beyond an age is the survival
        beyond = model.cs_cb(t, 0.0, [1.0], method=method)
        np.testing.assert_allclose(beyond, S, rtol=1e-6)


@pytest.mark.parametrize(
    "family", ["lognormal", "inverse_gaussian", "positive_stable"]
)
def test_every_family_has_the_bounds(family):
    x, Z, c, g = _data(seed=2)
    model = FrailtyFitter.create(sp.Weibull, family).fit(x, Z=Z, c=c, groups=g)
    region = model._lr_region()
    crit = chi2.ppf(0.9, 1)
    got = model.cb(9.0, [1.0], alpha_ci=0.1, method="lr")
    for end, side in zip(got, (-1, 1)):
        want = furthest(
            region.neg_ll,
            region.params,
            region._bounds,
            lambda v: float(model._at_estimates(v).sf(9.0, [1.0])),
            crit,
            side,
            starts=1,
        )
        assert end == pytest.approx(want, rel=5e-4)
    lower, upper = model.quantile_cb(0.1, [1.0])
    assert 0 < lower < model.qf(0.1, [1.0]) < upper
    lower, upper = model.kendall_tau_cb()
    assert 0 <= lower < model.kendall_tau < upper <= 1


def test_wald_bounds_with_no_frailty_found_are_those_without_it():
    # Units alike within and across groups: theta is estimated at 0
    rng = np.random.default_rng(8)
    x, g = 10 * rng.weibull(2.0, 60), np.tile(np.arange(20), 3)
    model = sp.WeibullFrailty.fit(np.sort(x), groups=g)
    assert model.theta < 1e-8
    plain = sp.Weibull.fit(x)
    t = [4.0, 9.0]
    np.testing.assert_allclose(model.sf(t), plain.sf(t), rtol=1e-6)
    np.testing.assert_allclose(
        model.quantile_cb([0.1, 0.5]),
        plain.quantile_cb([0.1, 0.5]),
        rtol=1e-3,
    )


def test_what_it_does_not_have_is_refused(model):
    with pytest.raises(ValueError, match="quantile_cb"):
        model.mean_cb([1.0])
    restored = type(model).from_dict(model.to_dict())
    np.testing.assert_allclose(
        restored.cb(9.0, [1.0]), model.cb(9.0, [1.0]), rtol=1e-9
    )
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="method='wald'"):
            restored.cb(9.0, [1.0], method=method)
    x, Z, c, g = _data()
    lasso = sp.WeibullFrailty.fit(x, Z=Z, c=c, groups=g, penalizer=0.1)
    for ask in (lasso.cb, lasso.quantile_cb):
        with pytest.raises(ValueError, match="penalty"):
            ask(0.5, [1.0])
    with pytest.raises(ValueError, match="'Z' is required"):
        model.cb(9.0)


@pytest.mark.parametrize(
    "fitter", [sp.WeibullFrailty, sp.CoxFrailty, sp.CoxMixedEffects]
)
def test_a_group_has_no_bound_and_the_call_says_why(fitter):
    # Python's TypeError: the curves take a group, and their bounds do not
    x, Z, c, g = _data()
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    calls = {"cb": ("sf", [8.0]), "quantile_cb": ("qf", [0.2])}
    if fitter is sp.WeibullFrailty:
        calls["cs_cb"] = ("cs", 2.0, 8.0)
    for name, (curve, *at) in calls.items():
        with pytest.raises(ValueError, match="takes no group.*narrow") as no:
            getattr(model, name)(*at, [1.0], group=3)
        assert f" {curve}(" in str(no.value)
        assert np.all(np.isfinite(getattr(model, curve)(*at, [1.0], group=3)))
    # What it says to use instead
    other = "marginal=False" if fitter is sp.CoxMixedEffects else "frailty=u"
    assert other in str(no.value)
    if fitter is sp.WeibullFrailty:
        given = model.cb([8.0], [1.0], frailty=1.2)
        assert given.shape == (1, 2)
        none = model.cb([8.0], [1.0], group=None)
        np.testing.assert_array_equal(none, model.cb([8.0], [1.0]))


def test_an_aliased_coefficient_does_not_spoil_the_bounds(model):
    x, Z, c, g = _data()
    twice = sp.WeibullFrailty.fit(
        x, Z=np.column_stack([Z, 3 * Z]), c=c, groups=g
    )
    assert np.isnan(twice.params).any()
    row = np.where(np.isnan(twice.beta), 0.0, [[1.0, 1 / 3]])
    for method in ("wald", "lr"):
        np.testing.assert_allclose(
            twice.cb(9.0, row, method=method),
            model.cb(9.0, [1.0], method=method),
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "dist, params, at",
    [
        (sp.Weibull, (10.0, 0.3), lambda H: 10 * H ** (1 / 0.3)),
        (sp.Gumbel, (10.0, 2.0), lambda H: 10 + 2 * np.log(H)),
        (sp.Weibull, (2e13, 2e-15), lambda H: np.where(H > 1, np.inf, 0)),
    ],
)
def test_lives_past_the_quantile_function_s_reach(dist, params, at):
    # A search asks for them by the thousand; the last is a baseline that
    # one search goes through, whose lives are too long to write (it took
    # minutes a bound when each was looked for by doubling).
    energy = np.array([11.0, 40.0, 700.0])
    with np.errstate(all="ignore"):
        got = far_lives(dist, np.array(params), energy)
        assert got == pytest.approx(at(energy), rel=1e-12)
