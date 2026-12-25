"""Likelihood-ratio bounds on a function that is at an edge of its range at
the estimate, but not over the whole likelihood region (#2040).

The survival past a ``Uniform``'s estimated end is 0 at the estimate, and
above 0 where the region holds a later end; the mean of a log-logistic life
is infinite where the estimate of its shape is at most 1, and finite where
the region holds a larger one. Both bounds came back as the edge, with no
warning. So can a quantile above the share of units estimated to fail,
whose bound was found, but short.

The ``Uniform``'s region is a triangle in its two ends, so its bounds are
written out; the others are found by hand along one parameter. On exact data
it computes them from that triangle itself, so each of its tests is on a
truncated fit too, with a window so wide that the region is the same: those
bounds are searched for.
"""

import warnings

import numpy as np
import pytest
from autograd import numpy as anp
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import betaln, gammaln
from scipy.stats import beta, chi2

import surpyval as sp
from surpyval._likelihood_ratio.search import PsiBoundSearch
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.univariate._lr_edge_start import EdgeStartSearch
from surpyval.univariate.parametric._lr_share_start import ShareStartSearch

LEVELS = [0.2, 0.05, 0.01]


@pytest.fixture(scope="module", params=["closed form", "searched"])
def uniform(request):
    x = np.random.default_rng(1).uniform(2, 9, 40)
    window = {} if request.param == "closed form" else {"tl": -1e3, "tr": 1e3}
    return sp.Uniform.fit(x, **window), x.min(), x.max(), len(x)


def _widest(uniform, alpha_ci):
    """The widest ``b - a`` of the region ``{a <= min, b >= max, b - a <=
    w}`` of ``n`` exact lives, whose likelihood is ``(b - a) ** -n``."""
    _, lo, hi, n = uniform
    return (hi - lo) * np.exp(chi2.ppf(1 - alpha_ci, 1) / (2 * n))


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_the_uniform_past_its_estimated_end(uniform, alpha_ci):
    model, lo, hi, _ = uniform
    w = _widest(uniform, alpha_ci)
    t = hi + 0.4 * (lo + w - hi)
    assert model.sf(t) == 0

    def cb(on):
        return no_warnings(model.cb, t, on=on, alpha_ci=alpha_ci, method="lr")

    # the latest end there is, lo + w, leaves the most survivors
    most = (lo + w - t) / w
    np.testing.assert_allclose(cb("sf"), [0, most], rtol=1e-6)
    np.testing.assert_allclose(cb("ff"), [1 - most, 1], rtol=1e-6)
    np.testing.assert_allclose(cb("Hf"), [-np.log(most), np.inf], rtol=1e-6)
    np.testing.assert_allclose(cb("hf"), [1 / (lo + w - t), np.inf], rtol=1e-6)


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_the_uniform_before_its_estimated_start(uniform, alpha_ci):
    model, lo, hi, _ = uniform
    w = _widest(uniform, alpha_ci)
    t = lo - 0.4 * (lo + w - hi)
    assert model.ff(t) == 0

    def cb(on):
        return no_warnings(model.cb, t, on=on, alpha_ci=alpha_ci, method="lr")

    most = (t - (hi - w)) / w
    np.testing.assert_allclose(cb("ff"), [0, most], rtol=1e-6)
    np.testing.assert_allclose(cb("sf"), [1 - most, 1], rtol=1e-6)
    np.testing.assert_allclose(cb("Hf"), [0, -np.log1p(-most)], rtol=1e-6)
    # 1 / (b - t), for any start at or before t: largest at the first end
    np.testing.assert_allclose(cb("hf"), [0, 1 / (hi - t)], rtol=1e-6)


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_the_uniform_density_past_an_end_is_largest_where_it_jumps(
    uniform, alpha_ci
):
    # 1 / (b - a) from the first end at which t is inside, 0 before it: an
    # extreme inside the region, which the check after a search does not
    # confirm, and it says so
    model, lo, hi, _ = uniform
    searched = np.isfinite(model.surv_data.t).any()
    w = _widest(uniform, alpha_ci)
    past = 0.4 * (lo + w - hi)
    for t, narrowest in (
        (hi + past, hi + past - lo),
        (lo - past, hi - lo + past),
    ):
        asked = {"on": "df", "alpha_ci": alpha_ci, "method": "lr"}
        if searched:
            with pytest.warns(RuntimeWarning, match="not confirmed"):
                bounds = model.cb(t, **asked)
        else:
            bounds = no_warnings(model.cb, t, **asked)
        np.testing.assert_allclose(bounds, [0, 1 / narrowest], rtol=1e-6)


def test_the_uniform_past_every_end_of_the_region(uniform):
    model, lo, hi, _ = uniform
    w = _widest(uniform, 0.05)
    bounds = no_warnings(
        model.cb, [lo + 1.001 * w, hi - 1.001 * w], method="lr"
    )
    np.testing.assert_array_equal(bounds, [[0, 0], [1, 1]])


def test_one_sided_bounds_past_the_uniforms_end(uniform):
    model, lo, hi, _ = uniform
    w = _widest(uniform, 0.1)
    t = hi + 0.4 * (lo + w - hi)
    upper = no_warnings(model.cb, t, alpha_ci=0.05, bound="upper", method="lr")
    np.testing.assert_allclose(upper, (lo + w - t) / w, rtol=1e-6)
    lower = no_warnings(model.cb, t, alpha_ci=0.05, bound="lower", method="lr")
    assert lower == 0


def test_the_survival_past_the_end_of_a_beta4_is_on_its_profile():
    x = 5 + 4 * np.random.default_rng(3).beta(3, 4, 60)
    model = sp.Beta4.fit(x)
    t = model.params[3] + 0.05
    assert model.sf(t) == 0
    upper = float(model.cb(t, bound="upper", alpha_ci=0.05, method="lr"))

    def nll(a, b, start, end):
        return -np.sum(beta.logpdf(x, a, b, start, end - start))

    def with_that_survival(v):
        # the end from the survival at t, the start before the first life
        a, b = np.exp(v[:2])
        start = x.min() - np.exp(v[2])
        end = start + (t - start) / beta.isf(upper, a, b)
        return nll(a, b, start, end) if end > x.max() else 1e6

    a, b, start, _ = model.params
    best = min(
        minimize(
            with_that_survival,
            [np.log(a), np.log(b * k), np.log(x.min() - start)],
            method="Nelder-Mead",
            options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-11},
        ).fun
        for k in (1, 3, 9)
    )
    deviance = 2 * (best - nll(*model.params))
    np.testing.assert_allclose(deviance, chi2.ppf(0.9, 1), rtol=1e-3)


@pytest.fixture(scope="module")
def loglogistic():
    """A log-logistic fit with a shape just below 1."""
    u = np.random.default_rng(2).random(60)
    x = 10 * (1 / u - 1) ** (1 / 0.8)
    model = sp.LogLogistic.fit(x)
    assert 0.9 < model.params[1] < 1
    return model, x


def _least_over_the_region(model, x, alpha_ci, f, hr=1.0):
    """The least ``f(alpha, shape)`` over the region of a log-logistic fit
    to ``x`` (with a hazard ratio ``hr``), for an ``f`` that rises with
    ``alpha``: at the smallest ``alpha`` of the region at each shape above
    ``1 / hr``."""

    def nll(log_alpha, shape):
        s = shape * (np.log(x) - log_alpha)
        return -np.sum(
            np.log(hr * shape / x) + s - (1 + hr) * np.logaddexp(0, s)
        )

    alpha, shape = model.params
    log_alpha = np.log(alpha)
    limit = nll(log_alpha, shape) + 0.5 * chi2.ppf(1 - alpha_ci, 1)

    def at(k):
        best = minimize_scalar(
            lambda v: nll(v, k),
            bounds=(log_alpha - 2, log_alpha + 2),
            method="bounded",
        )
        if best.fun >= limit:
            return np.inf
        smallest = brentq(lambda v: nll(v, k) - limit, best.x - 3, best.x)
        return f(np.exp(smallest), k)

    shapes = np.linspace(1.001, 2.0, 300) / hr
    values = [at(k) for k in shapes]
    i = int(np.argmin(values))
    return minimize_scalar(
        at,
        bounds=(shapes[max(i - 1, 0)], shapes[i + 1]),
        method="bounded",
        options={"xatol": 1e-10},
    ).fun


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_a_mean_that_is_infinite_at_the_estimate(loglogistic, alpha_ci):
    model, x = loglogistic
    assert model.mean() == np.inf
    lower, upper = no_warnings(model.mean_cb, alpha_ci=alpha_ci, method="lr")
    least = _least_over_the_region(
        model, x, alpha_ci, lambda a, k: a * (np.pi / k) / np.sin(np.pi / k)
    )
    np.testing.assert_allclose(lower, least, rtol=1e-5)
    assert upper == np.inf


def test_a_residual_life_that_is_infinite_at_the_estimate(loglogistic):
    model, x = loglogistic
    t = 40.0

    def residual_life(alpha, k):
        # int_t^inf S / S(t), S = 1 / (1 + (u / alpha) ** k)
        z = 1 / (1 + (t / alpha) ** k)
        p, q = 1 - 1 / k, 1 / k
        whole = np.exp(betaln(p, q)) * beta.cdf(z, p, q)
        return alpha / k * whole / z

    lower, upper = no_warnings(model.mrl_cb, t, method="lr")
    least = _least_over_the_region(model, x, 0.05, residual_life)
    np.testing.assert_allclose(lower, least, rtol=1e-4)
    assert upper == np.inf
    boot = no_warnings(
        model.mrl_cb,
        [t, np.nan],
        method="bootstrap",
        n_boot=200,
        random_state=1,
    )
    assert 0.5 * least < boot[0, 0] < 2 * least
    assert boot[0, 1] == np.inf
    assert np.all(np.isnan(boot[1]))


def test_a_residual_life_bound_from_shapes_near_1():
    # The upper end is at a shape of 1.0011, where the integral of the slow
    # tail did not settle (it warned); the lives are LogLogistic(10, 1.8)
    u = np.random.default_rng(0).uniform(size=30)
    model = sp.LogLogistic.fit(10 * (1 / u - 1) ** (1 / 1.8))
    lower, upper = no_warnings(model.mrl_cb, 2.0, method="lr")
    # (the region's extremes, found by a search round its boundary)
    np.testing.assert_allclose(
        [lower, upper], [12.35196096, 9934.436661], rtol=1e-7
    )
    # A zero-inflated model's mass at 0 is behind a survivor to t
    x = np.concatenate([model.data["x"], np.zeros(3)])
    inflated = sp.LogLogistic.fit(x, zi=True)
    # (at a shape of 1.0011 the mean magnifies an error in the shape 900
    # times: the search's 1e-8 is 1e-5 here, on Python 3.11 without AVX-512)
    np.testing.assert_allclose(
        no_warnings(inflated.mrl_cb, 2.0, method="lr"),
        [lower, upper],
        rtol=1e-4,
    )


@pytest.mark.parametrize("name", ["mean_cb", "mrl_cb"])
def test_the_wald_bounds_of_an_infinite_mean_warn(loglogistic, name):
    model = loglogistic[0]
    args = (40.0,) if name == "mrl_cb" else ()
    for bound in ("two-sided", "lower", "upper"):
        with pytest.warns(UserWarning, match="infinite at the esti") as seen:
            bounds = getattr(model, name)(*args, bound=bound)
        assert len(seen) == 1
        assert "'lr' or 'bootstrap'" in str(seen[0].message)
        assert np.all(np.isinf(bounds))


def test_a_shape_whose_whole_region_is_below_1_has_an_infinite_mean():
    u = np.random.default_rng(2).random(60)
    model = sp.LogLogistic.fit(10 * (1 / u - 1) ** (1 / 0.5))
    assert model.param_cb("beta", method="lr")[1] < 1
    bounds = no_warnings(model.mean_cb, method="lr")
    np.testing.assert_array_equal(bounds, [np.inf, np.inf])


def test_a_limited_failure_population_keeps_its_infinite_bounds():
    rng = np.random.default_rng(3)
    x = np.where(rng.random(100) < 0.4, np.inf, 5 * rng.weibull(2, 100))
    model = sp.Weibull.fit(
        np.minimum(x, 12.0), c=(x > 12).astype(int), lfp=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for method in ("wald", "lr"):
            np.testing.assert_array_equal(
                model.mean_cb(method=method), [np.inf, np.inf]
            )


def test_a_discrete_life_with_an_infinite_mean():
    # a beta-geometric life: (a + b - 1) / (a - 1) for a > 1
    rng = np.random.default_rng(1)
    x = rng.geometric(np.clip(rng.beta(0.8, 3, 80), 1e-3, 1))
    model = sp.BetaGeometric.fit(x)
    a, b = model.params
    assert a < 1 and model.mean() == np.inf

    def nll(a, b):
        return -np.sum(betaln(a + 1, b + x - 1) - betaln(a, b))

    lower, upper = no_warnings(model.mean_cb, method="lr")
    assert upper == np.inf
    # the least deviance with that mean, b = (mean - 1) (a - 1)
    best = minimize_scalar(
        lambda a: nll(a, (lower - 1) * (a - 1)),
        bounds=(1.001, 20),
        method="bounded",
        options={"xatol": 1e-10},
    )
    np.testing.assert_allclose(
        2 * (best.fun - nll(*model.params)), chi2.ppf(0.95, 1), rtol=1e-4
    )


@pytest.fixture(scope="module")
def limited():
    # 8 failures of 20 units, estimated as 41% that can fail
    x = [0.2199, 0.7852, 0.9995, 2.7473, 2.7889, 2.89, 4.4883, 15.9614]
    x, c = np.r_[x, np.full(12, 17.2338)], np.repeat([0, 1], [8, 12])
    return sp.Weibull.fit(x, c=c, lfp=True), x, c


def _least_deviance(limited, median):
    """The least deviance of a limited-failure Weibull with this median,
    over its shape and its share above one half."""
    model, x, c = limited

    def neg_ll(v):
        beta, share = np.exp(v[0]), 0.5 + 0.5 / (1 + np.exp(-v[1]))
        alpha = median / (-np.log1p(-0.5 / share)) ** (1 / beta)
        z = (x / alpha) ** beta
        failed = np.log(share * beta / x) + np.log(z) - z
        survived = np.log(1 - share + share * np.exp(-z))
        return -np.where(c == 0, failed, survived).sum()

    return 2 * (
        min(
            minimize(
                neg_ll,
                [log_shape, logit],
                method="Nelder-Mead",
                options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000),
            ).fun
            for log_shape in (-0.5, 0.0)
            for logit in (-2.0, 1.0, 6.0)
        )
        - model.neg_ll()
    )


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_a_quantile_above_the_share_estimated_to_fail(limited, alpha_ci):
    # The search started from a point of the region where every unit fails,
    # and stayed there: 11.87 for 5.34 at 95%, with no warning
    model, *_ = limited
    assert model.lfp_p < 0.5 and model.qf(0.5) == np.inf
    ((lower, upper),) = no_warnings(
        model.quantile_cb, [0.5], alpha_ci=alpha_ci, method="lr"
    )
    crit = chi2.ppf(1 - alpha_ci, 1)
    assert upper == np.inf
    assert _least_deviance(limited, lower) == pytest.approx(crit, abs=1e-5)
    assert _least_deviance(limited, 0.99 * lower) > crit


def _mean_with_hazard_ratio(alpha, beta, hr):
    """The mean of ``(1 + (t / alpha) ** beta) ** -hr``."""
    if beta * hr <= 1:
        return np.inf
    return alpha * np.exp(
        gammaln(1 + 1 / beta) + gammaln(hr - 1 / beta) - gammaln(hr)
    )


@pytest.mark.parametrize(
    "beta, hr", [(3.0, 1.5), (3.0, 0.4), (1.7, 0.7), (3.0, 0.3), (1.4, 0.5)]
)
def test_the_mean_of_a_heavy_tail_with_a_hazard_ratio(beta, hr):
    # (beta * hr at most 1: -91.4 and -28.3 for infinity)
    model = sp.LogLogistic.from_params([10.0, beta], hr=hr)
    mean = no_warnings(model.mean)
    np.testing.assert_allclose(
        mean, _mean_with_hazard_ratio(10.0, beta, hr), rtol=1e-10
    )


def test_the_bounds_on_a_mean_with_a_hazard_ratio(loglogistic):
    _, x = loglogistic
    model = sp.LogLogistic.fit(x, hr=0.7)
    assert model.params[1] * 0.7 < 1 and model.mean() == np.inf
    lower, upper = no_warnings(model.mean_cb, method="lr")
    least = _least_over_the_region(
        model, x, 0.05, lambda *p: _mean_with_hazard_ratio(*p, 0.7), hr=0.7
    )
    assert lower == pytest.approx(least, rel=1e-5)
    assert upper == np.inf
    with pytest.warns(UserWarning, match="infinite at the estimate"):
        assert (model.mean_cb() == np.inf).all()


def test_the_mean_of_a_heavy_tailed_custom_distribution():
    # A Pareto life from 0, S(t) = (1 + t) ** -b: its likelihood, its mean
    # 1 / (b - 1) and the ends of its interval are all written out. The mean
    # came out as a number where it is infinite, and so did its bounds.
    pareto = sp.CustomDistribution(
        "ParetoOfTheEdgeTests",
        lambda t, b: b * anp.log1p(t),
        ["b"],
        ((0, None),),
        (0, np.inf),
    )
    for b, mean in ((2.5, 1 / 1.5), (1.3, 1 / 0.3), (1.0, np.inf)):
        got = no_warnings(pareto.from_params([b]).mean)
        np.testing.assert_allclose(got, mean, rtol=1e-9)
    # (the second moment of S is 2 / ((b - 1) (b - 2)))
    np.testing.assert_allclose(pareto.moment(2, 2.5), 2 / 0.75, rtol=1e-9)
    assert pareto.moment(2, 1.9) == np.inf

    n = 50
    x = np.random.default_rng(3).uniform(size=n) ** (-1 / 0.95) - 1
    model = pareto.fit(x, init=[1.0])
    b_hat = n / np.log1p(x).sum()
    np.testing.assert_allclose(model.params, b_hat, rtol=1e-6)
    assert b_hat < 1

    def excess(b):
        ratio = b / b_hat
        return 2 * n * (ratio - 1 - np.log(ratio)) - chi2.ppf(0.95, 1)

    largest = brentq(excess, b_hat, 3 * b_hat)
    assert largest > 1
    lower, upper = no_warnings(model.mean_cb, method="lr")
    assert lower == pytest.approx(1 / (largest - 1), rel=1e-5)
    assert upper == np.inf
    with pytest.warns(UserWarning, match="infinite at the estimate"):
        assert (model.mean_cb() == np.inf).all()


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_one_free_parameter(alpha_ci):
    # Its interval, which is the region, can be found without a point inside
    crit = chi2.ppf(1 - alpha_ci, 1)
    x = np.random.default_rng(1).uniform(0, 9, 40)
    model = sp.Uniform.fit(x, fixed={"a": 0.0})
    end = x.max() * np.exp(crit / 80)
    t = x.max() + 0.4 * (end - x.max())
    got = no_warnings(model.cb, t, alpha_ci=alpha_ci, method="lr")
    np.testing.assert_allclose(got, [0, 1 - t / end], rtol=1e-3)
    got = no_warnings(model.cb, 1.01 * end, alpha_ci=alpha_ci, method="lr")
    np.testing.assert_array_equal(got, [0, 0])

    x = 10 * (np.random.default_rng(0).uniform(size=60) ** -1 - 1) ** (1 / 0.9)
    model = sp.LogLogistic.fit(x, fixed={"alpha": 10.0})
    shape = quietly(model.param_cb, "beta", alpha_ci=alpha_ci, method="lr")[1]
    lower, upper = no_warnings(model.mean_cb, alpha_ci=alpha_ci, method="lr")
    least = _mean_with_hazard_ratio(10.0, shape, 1.0)
    assert lower == pytest.approx(least, rel=1e-5)
    assert upper == np.inf


@pytest.mark.parametrize("on", ["hf", "df"])
@pytest.mark.parametrize("shape", [0.9, 1.1])
def test_the_hazard_at_zero_goes_from_one_edge_to_the_other(on, shape):
    # A Weibull's hazard and density at 0 are infinite for a shape below 1
    # and 0 for one above it: a region that holds both has both as bounds,
    # and one that does not has the edge of its own side.
    x = 10 * (-np.log1p(-(np.arange(30) + 0.5) / 30)) ** (1 / shape)
    model = sp.Weibull.fit(x)
    at_the_fit = np.inf if shape < 1 else 0.0
    assert getattr(model, on)(0.0) == at_the_fit

    def deviance_at_one():
        ll = -len(x) * (np.log(x.mean()) + 1)
        return 2 * (-ll - model.neg_ll())

    # (the shape's region holds 1 where its deviance there is below the
    # critical value)
    alpha = chi2.sf(deviance_at_one(), 1)
    for alpha_ci, expected in (
        (0.9 * alpha, [0, np.inf]),
        (min(1.2 * alpha, 0.99), [at_the_fit, at_the_fit]),
    ):
        bounds = quietly(model.cb, 0.0, on=on, alpha_ci=alpha_ci, method="lr")
        np.testing.assert_array_equal(bounds, expected)


# A survival below the smallest normal double, 2.2e-308, but not yet 0


@pytest.fixture(scope="module")
def worn():
    x = [1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 9]
    c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    return {"x": x, "c": c, "n": [1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1]}


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_a_survival_that_is_subnormal_at_the_estimate(worn, alpha_ci):
    # Discretize(Weibull) and DiscreteWeibull are one model
    model = sp.Discretize(sp.Weibull).fit(**worn)
    same = sp.DiscreteWeibull.fit(**worn)
    t = [237, 240, 243, 246]
    survival = model.sf(t)
    assert 0 < survival[2] < survival[1] < np.finfo(float).tiny
    bounds = {}
    for on in ("sf", "ff", "Hf"):
        asked = {"on": on, "alpha_ci": alpha_ci, "method": "lr"}
        bounds[on] = no_warnings(model.cb, t, **asked)
        np.testing.assert_allclose(
            bounds[on], no_warnings(same.cb, t, **asked), rtol=1e-5
        )
    lower, upper = bounds["sf"].T
    assert np.all(lower < 1e-307)
    # (falling, through the two counts that had no bound)
    assert np.all(np.diff(upper) < 0) and upper[-1] > 0
    if alpha_ci / 2 < 0.01:
        return  # (past the levels the bounds are tested at: it warns)
    one = {"alpha_ci": alpha_ci / 2, "method": "lr"}
    for k, bound in enumerate(("lower", "upper")):
        np.testing.assert_allclose(
            no_warnings(model.cb, t, bound=bound, **one),
            bounds["sf"][:, k],
            rtol=1e-5,
        )


@pytest.mark.parametrize("family", ["Weibull", "Gumbel"])
def test_the_greatest_survival_where_the_estimates_is_subnormal(worn, family):
    # log(-log sf) is linear in log time (Weibull) or time (Gumbel), so the
    # region is searched along it: the least of the other parameter's
    # deviance at each value
    dist = getattr(sp, family)
    model = dist.fit(**worn)
    t = float(model.isf(1e-315))
    assert 0 < model.sf(t) < np.finfo(float).tiny
    y = np.log(t) if family == "Weibull" else t
    data, nll_hat = model.surv_data, model.neg_ll()

    def deviance(value):
        def neg_ll(slope):
            at = y - value / slope
            params = (
                (np.exp(at), slope) if family == "Weibull" else (at, 1 / slope)
            )
            return dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0)

        b = model.params[1] if family == "Weibull" else 1 / model.params[1]
        found = minimize_scalar(
            neg_ll, bounds=(b / 4, b * 2), method="bounded"
        )
        return 2 * (found.fun - nll_hat) - chi2.ppf(0.95, 1)

    at_fit = np.log(float(model.Hf(t)))
    most = np.exp(-np.exp(brentq(deviance, at_fit - 4, at_fit)))
    lower, upper = no_warnings(model.cb, t, method="lr")
    assert lower == 0
    np.testing.assert_allclose(upper, most, rtol=1e-4)


def test_issue_2043_a_quantile_past_a_share_whose_likelihood_is_level():
    # 13 failures seen in a window and two units censored: the likelihood is
    # level in the share that ever fails, estimated at 1e-11, so the quantile
    # is infinite at the fit. No walk of the parameters has a share above
    # 0.4, and both bounds were infinite (0.34 raised an error).
    x = [5.26, 12.38, 8.52, 8.6, 12.09, 7.0, 4.7, 11.56, 11.17, 4.78, 3.86]
    x = np.array([*x, 12.69, 7.73, 6.06, 26.22])
    c = np.array([0] * 13 + [1, 1])
    tr = np.where(c == 0, 13.1, np.inf)
    model = sp.Exponential.fit(x, c=c, tl=3.64, tr=tr, lfp=True)
    assert model.lfp_p < 0.4 and model.qf(0.4) == np.inf

    def ff(t, rate):
        return -np.expm1(-rate * np.asarray(t))

    def loss(rate, share):
        # (the share cancels for a failure in the window)
        seen = np.log(rate) - rate * x[:13]
        seen = seen - np.log(ff(13.1, rate) - ff(3.64, rate))
        open_ = np.log1p(-share * ff(x[13:], rate))
        open_ = open_ - np.log1p(-share * ff(3.64, rate))
        return -(seen.sum() + open_.sum())

    # (as the rate goes to 0 the failures are uniform over the window)
    least = 13 * np.log(13.1 - 3.64)
    assert model.neg_ll() == pytest.approx(least, abs=1e-6)

    def quantile(share, crit):
        rate = brentq(lambda r: 2 * (loss(r, share) - least) - crit, 1e-6, 1.0)
        return -np.log1p(-0.4 / share) / rate

    for alpha_ci, known in ((0.2, 17.39), (0.05, 6.70), (0.01, 3.66)):
        crit = chi2.ppf(1 - alpha_ci, 1)
        lowest = minimize_scalar(
            quantile,
            bounds=(0.41, 1 - 1e-9),
            args=(crit,),
            method="bounded",
            options={"xatol": 1e-9},
        ).fun
        assert lowest == pytest.approx(known, abs=0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = model.quantile_cb(0.4, alpha_ci=alpha_ci, method="lr")
            # (one-sided at half the level, to 99%: the same end)
            tail = max(alpha_ci / 2, 0.01)
            lower = model.quantile_cb(
                0.4, alpha_ci=tail, bound="lower", method="lr"
            )
        assert got[0] == pytest.approx(lowest, rel=1e-5)
        if tail == alpha_ci / 2:
            assert lower == pytest.approx(lowest, rel=1e-5)
        assert got[1] == np.inf


def test_issue_2043_a_quantile_past_every_share_allowed_is_infinite():
    # The 80% interval on the share ends below 0.9: no end is finite, and
    # nothing is in doubt.
    x = np.r_[2.1, 3.4, 4.2, 5.0, 5.9, 7.3, [12.0] * 12]
    c = np.r_[[0] * 6, [1] * 12]
    model = sp.Weibull.fit(x, c=c, lfp=True)
    most = model.param_cb("lfp_p", alpha_ci=0.2, bound="upper", method="lr")
    assert most < 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.quantile_cb(0.9, alpha_ci=0.2, method="lr")
    np.testing.assert_array_equal(np.ravel(got), [np.inf, np.inf])


# Right truncated failures, and units still alive, with the share that fails
# estimated next to 0: the 40% quantile's lower ends below are where the
# deviance, by a likelihood apart from SurPyval's, is the critical value.
SHORT_GAMMA = [2.84, 0.67, 1.93, 0.92, 12.46, 24.88, 6.99, 3.37, 7.03, 6.2]
SHORT_GAMMA += [2.64, 8.44, 0.03, 22.42, 13.1, 5.27, 0.26, 3.65, 6.67, 4.91]
SHORT_GAMMA += [1.92, 12.3, 26.34, 32.24, 7.35]
GAMMA_TR = [21.37, 12.04, 30.82, 17.81, 23.27, 38.79, 9.04, 40.58, 13.51]
GAMMA_TR += [10.03, 19.18, 12.91, 33.89, 27.31, 29.12, 37.43, 29.44, 25.38]
GAMMA_TR += [22.56, 19.83, 28.63]
FAR_LOGLOGISTIC = [3.87, 7.11, 10.26, 4.33, 3.28, 6.14, 4.8, 12.5, 6.22]
FAR_LOGLOGISTIC += [3.5, 6.1, 5.49, 4.3, 7.32, 10.53, 14.29, 14.68, 12.79]
FAR_LOGLOGISTIC += [7.73, 6.92, 6.07, 5.81, 12.09, 3.37, 10.89, 4.52, 11.96]
FAR_LOGLOGISTIC += [11.18, 4.03, 4.94, 13.88, 11.05, 5.5, 11.41, 10.82]
FAR_LOGLOGISTIC += [15.06, 4.68, 5.16, 3.93, 8.34, 13.42, 3.31, 4.34, 8.0]
FAR_LOGLOGISTIC += [4.77, 5.62, 6.48, 11.66, 8.42, 5.37, 13.72, 7.64, 10.04]
FAR_LOGLOGISTIC += [5.24, 5.7, 12.72, 3.32, 77.24, 23.35, 66.03]


@pytest.mark.parametrize(
    "dist, x, failed, window, known",
    [
        # (was 110.89, with no warning)
        (sp.Gamma, SHORT_GAMMA, 21, {"tr": GAMMA_TR}, 18.268),
        # (was infinite; a shape going to 0 allows any quantile)
        (sp.LogLogistic, FAR_LOGLOGISTIC, 57, {"tl": 3.26, "tr": 15.94}, 0),
    ],
    ids=["short", "a shape going to 0"],
)
def test_issue_2043_the_lower_end_over_every_share(
    dist, x, failed, window, known
):
    alive = len(x) - failed
    window = dict(window)
    ends = np.broadcast_to(window["tr"], (failed,))
    window["tr"] = np.r_[ends, np.full(alive, np.inf)]
    c = np.r_[np.zeros(failed), np.ones(alive)]
    model = dist.fit(x, c=c, lfp=True, **window)
    assert model.lfp_p < 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = np.ravel(model.quantile_cb(0.4, method="lr"))
    assert lower == pytest.approx(known, rel=1e-4, abs=1e-100)
    assert upper == np.inf


def test_issue_2043_a_window_without_its_digits_is_not_in_the_region():
    # With a shape of 3e-16 the likelihood of these 25 lives read as inside
    # the 99% region, at a drop of 4.24 for 7.99, and the lower end as 0.
    x = [5.91, 5.18, 5.75, 11.15, 14.08, 9.32, 6.82, 13.78, 9.37, 6.1, 7.67]
    x += [13.71, 11.87, 12.11, 11.63, 4.55, 5.66, 9.44, 20.54, 8.17, 8.74]
    x += [19.97, 11.92, 10.44, 11.07]
    tl = [1.54, 4.6, 3.6, 1.91, 0.69, 3.22, 4.8, 3.02, 1.1, 2.89, 4.55, 3.9]
    tl += [3.56, 3.29, 3.72, 2.13, 4.09, 4.52, 1.09, 4.52, 1.54, 4.6, 3.6]
    tl += [1.91, 0.69]
    tr = [11.82, 14.76, 10.55, 13.19, 17.31, 12.21, 16.38, 18.74, 11.27]
    tr += [12.14, 18.96, 17.74, 21.83, 17.78, 18.13, 17.85, 20.6, 18.24]
    tr += [22.76, 10.29, *[np.inf] * 5]
    model = sp.Weibull.fit(x, c=[0] * 20 + [1] * 5, tl=tl, tr=tr, lfp=True)
    searches = model._lr_extended()
    crit = float(chi2.ppf(0.99, 1))
    ends = (-708.0, 709.0)
    free = [0, 1, 2]
    box = [(None, None)] * 3
    search = ShareStartSearch(
        searches, lambda theta: 0.0, free, crit, ends, box
    )

    def at(*theta):
        return np.array(
            [c.to_u(v) for c, v in zip(search.coords, theta, strict=True)]
        )

    lost = at(7.5, 3.07e-16, 0.65)
    assert search.dev_u(lost) < crit
    assert not search._holds(lost)
    # (a point of the region, and one outside it)
    assert search._holds(at(13.35, 2.07, 0.593))
    assert not search._holds(at(1.0, 1.0, 0.5))


@pytest.mark.parametrize("dist", [sp.Exponential, sp.Weibull])
def test_issue_2043_a_share_the_data_say_nothing_of(dist):
    # Every life right truncated: the share cancels, and the fit leaves it at
    # its start, 0.6. A quantile past that is infinite there, and at a share
    # of 1 just as likely: its lower end is that of the plain model.
    x = 10 * np.random.default_rng([0, 12]).weibull(1.8, 400)
    x = x[x < 12.0][:40]
    model, plain = (dist.fit(x, tr=12.0, lfp=lfp) for lfp in (True, False))
    assert model.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-6)
    assert model.qf(0.7) == np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = np.ravel(model.quantile_cb(0.7, method="lr"))
        low = np.ravel(plain.quantile_cb(0.7, method="lr"))[0]
    if dist is sp.Exponential:
        # The likelihood rises until the rate is 0, where the lives are
        # uniform on the window. The plain bound is measured from where the
        # fit stopped, at 8e-7, and is 0.002% short of the one from there
        def deviance(rate):
            seen = -np.expm1(-12.0 * rate) / (12.0 * rate)
            return 2 * (rate * x.sum() + x.size * np.log(seen))

        crit = chi2.ppf(0.95, 1)
        low = -np.log(0.3) / brentq(lambda r: deviance(r) - crit, 1e-4, 1)
    assert got[0] == pytest.approx(low, rel=1e-5)
    assert got[1] == np.inf


@pytest.mark.parametrize("search", [EdgeStartSearch, ShareStartSearch])
def test_issue_2043_a_bound_too_large_to_square_is_kept(search, monkeypatch):
    # Settling a bound along the region's boundary squares differences of it.
    # A Normal's quantile that ran off with its scale was past what a double
    # can square, and quantile_cb raised an OverflowError, on some machines
    # (25 lives seen in a window, lfp=True). The bound stays as it was found.
    model = sp.Normal.fit([31.0, 49.3, 48.0, 41.1, 51.2, 45.1, 44.3, 40.0])
    searches = model._lr_searches()
    crit = float(chi2.ppf(0.95, 1))

    def far(*args):
        return (1e200) ** 2

    with pytest.raises(OverflowError):
        far()
    monkeypatch.setattr(PsiBoundSearch, "_along_boundary", far)
    found = search(
        searches,
        lambda theta: theta[0],
        [0, 1],
        crit,
        (-1e300, 1e300),
        searches._lr_region([0, 1], crit)[0],
    )
    inside = np.array(found.u_hat)
    answer = found.psi_u(inside)
    found.known.append((answer, inside))
    # (out to the boundary, the step before, is still made)
    assert found.settle(-1.0, answer) < answer
    # and it is said to be in doubt
    assert found.unsettled_sides == {-1.0}


def test_issue_2043_a_quantile_that_runs_off_says_so(monkeypatch):
    # The 99% region of 15 lives, all seen in a window, holds a Normal's
    # quantile as low as you like: the number the search stopped at (-1.5e16
    # on one machine, -2.9e15 on another) came with no warning.
    x = [3.1, 4.4, 5.2, 6.9, 7.7, 12.0, 12.0]
    model = sp.Exponential.fit(x, c=[0] * 5 + [1] * 2, lfp=True)
    searches = model._lr_extended()
    crit = float(chi2.ppf(0.99, 1))

    def unsettled(ends, found):
        search = ShareStartSearch(
            searches, lambda theta: 0.0, [0, 1], crit, ends, [(None, None)] * 2
        )
        monkeypatch.setattr(search, "_found", lambda *args: found)
        assert search.run(True, True, [], None) == found
        return search.unsettled_sides

    own, log = (-1e300, 1e300), (-708.0, 709.0)
    assert unsettled(own, (-1.5e16, np.inf)) == {-1.0}
    assert unsettled(own, (-1.5e16, 2e12)) == {-1.0, 1.0}
    assert unsettled(own, (-250.0, 4000.0)) == set()
    assert unsettled(own, (-np.inf, np.inf)) == set()
    # (1e300, the end of the scale, is how the search has infinity)
    assert unsettled(own, (32.0, 1e300)) == set()
    assert unsettled(log, (-60.0, 600.0)) == set()


def test_issue_2043_a_right_infinite_end_has_no_warning():
    # Ordinary lives, half of them still alive: the upper end is infinite.
    x = [21.0, 26.5, 30.2, 33.8, 35.1, 38.9, 41.0, 43.7]
    model = sp.Normal.fit([*x, *[44.0] * 6], c=[0] * 8 + [1] * 6, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = np.ravel(model.quantile_cb(0.5, alpha_ci=0.01, method="lr"))
    assert np.isfinite(got[0]) and got[1] == np.inf
