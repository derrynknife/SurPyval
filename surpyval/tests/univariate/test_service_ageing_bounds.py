"""The bounds of a life that ages with the time since a service
(``ServiceAgeing``), each against its definition: the Wald ones against the
curvature of a likelihood written out in the test, the likelihood-ratio
ones against that likelihood maximised with the quantity held at the bound,
the bootstrap ones against refits made one by one."""

import warnings

import numpy as np
import pytest
from scipy import optimize, stats

import surpyval as sp
from surpyval.tests.univariate.test_service_ageing import (
    quick_log_lik,
    vases,
)
from surpyval.utils.ways_out import MissingBound

WEIBULL = sp.WeibullServiceAgeing
SHAPES = {
    "exponential": {},
    "straight line": {"rate": "power", "fixed": {"p": 1.0}},
    "power": {"rate": "power"},
}


@pytest.fixture(scope="module")
def data():
    days, changes = vases(n_each=20, seed=21)
    c = (days > 15).astype(int)
    x = np.minimum(days, 15.0)
    return x, [w[w < t] for w, t in zip(changes, x)], c


@pytest.fixture(scope="module", params=list(SHAPES))
def fitted(request, data):
    x, services, c = data
    model = WEIBULL.fit(x, services, c, **SHAPES[request.param])
    rows = [(t, list(w), k, 1, 0.0) for t, w, k in zip(x, services, c)]

    def log_lik(params):
        return quick_log_lik(
            "Weibull", params[:2], model.rate_shape, params[2:], rows
        )

    free = 4 if request.param == "power" else 3
    return model, log_lik, free


def to_params(model, u, free):
    """Parameters from logs of the free ones (``b`` as it is)."""
    params = np.array(model.params, dtype=float)
    params[:free] = np.exp(u)
    return params


def test_the_covariance_is_the_inverse_curvature(fitted):
    model, log_lik, free = fitted
    at = np.log(model.params[:free])
    h = 1e-3
    step = h * np.eye(free)

    def f(u):
        return -log_lik(to_params(model, u, free))

    H = np.array(
        [
            [
                (f(at + a + b) - f(at + a - b) - f(at - a + b) + f(at - a - b))
                / (4 * h * h)
                for a in step
            ]
            for b in step
        ]
    )
    slope = model.params[:free]
    cov = np.linalg.inv(H) * np.outer(slope, slope)
    np.testing.assert_allclose(
        model.covariance()[:free, :free], cov, rtol=1e-3
    )
    assert (model.covariance()[free:] == 0).all()
    np.testing.assert_allclose(
        model.standard_errors() ** 2, np.diag(model.covariance())
    )


def quantities(model):
    """What is bounded on its log: the bound asked for, and the quantity
    as a function of the parameters."""

    def at(params):
        return WEIBULL.from_params(params, rate=model.rate_shape)

    out = {
        "ageing_rate": (
            lambda **kw: model.ageing_rate_cb(3.0, **kw),
            lambda q: at(q).ageing_rate(3.0),
        ),
        "quantile": (
            lambda **kw: model.quantile_cb_at_interval(0.2, 3.0, **kw),
            lambda q: at(q).qf_at_interval(0.2, 3.0),
        ),
        "mean": (
            lambda **kw: model.mean_cb_at_interval(3.0, **kw),
            lambda q: at(q).mean_at_interval(3.0),
        ),
        "effect on the mean": (
            lambda **kw: model.interval_effect_cb(1.0, than=4.0, **kw),
            lambda q: at(q).interval_effect(1.0, than=4.0),
        ),
        "effect on a quantile": (
            lambda **kw: model.interval_effect_cb(1.0, 4.0, p=0.1, **kw),
            lambda q: at(q).interval_effect(1.0, 4.0, p=0.1),
        ),
        "Hf": (
            lambda **kw: model.cb_at_interval(9.0, 3.0, on="Hf", **kw),
            lambda q: at(q).at_interval(3.0).Hf(9.0),
        ),
        "Hf of the effective age": (
            lambda **kw: model.cb(14.0, on="Hf", **kw),
            lambda q: at(q).Hf(14.0),
        ),
    }
    for j, name in enumerate(model.parameter_names):
        if name not in model.fixed:
            out[name] = (
                lambda name=name, **kw: model.param_cb(name, **kw),
                lambda q, j=j: q[j],
            )
    return out


def test_wald_bounds_are_the_delta_method(fitted):
    model, _, free = fitted
    at = np.log(model.params[:free])
    slope = model.params[:free]
    cov = model.covariance()[:free, :free] / np.outer(slope, slope)
    for name, (cb, value) in quantities(model).items():
        if name.startswith("Hf") or name == "b":
            continue  # on the distribution's own scale, below
        g = np.array(
            [
                (
                    np.log(value(to_params(model, at + e, free)))
                    - np.log(value(to_params(model, at - e, free)))
                )
                / 2e-5
                for e in 1e-5 * np.eye(free)
            ]
        )
        se = np.sqrt(g @ cov @ g)
        for bound, z in (
            ("two-sided", stats.norm.ppf([0.05, 0.95])),
            ("lower", stats.norm.ppf(0.1)),
            ("upper", stats.norm.ppf(0.9)),
        ):
            np.testing.assert_allclose(
                cb(alpha_ci=0.1, bound=bound),
                value(model.params) * np.exp(z * se),
                rtol=1e-4,
                err_msg=name,
            )
    if "b" in model.parameter_names:
        j = model.parameter_names.index("b")
        se = model.standard_errors()[j]
        np.testing.assert_allclose(
            model.param_cb("b"),
            model.params[j] + stats.norm.ppf([0.025, 0.975]) * se,
        )


def test_wald_bounds_on_the_survival_are_on_the_log_of_the_hazard(fitted):
    """A Weibull's band is on ``log Hf``, by the delta method."""
    model, _, free = fitted
    at = np.log(model.params[:free])
    slope = model.params[:free]
    cov = model.covariance()[:free, :free] / np.outer(slope, slope)
    for name in ("Hf", "Hf of the effective age"):
        cb, value = quantities(model)[name]
        g = np.array(
            [
                (
                    np.log(value(to_params(model, at + e, free)))
                    - np.log(value(to_params(model, at - e, free)))
                )
                / 2e-5
                for e in 1e-5 * np.eye(free)
            ]
        )
        se = np.sqrt(g @ cov @ g)
        expected = value(model.params) * np.exp(
            stats.norm.ppf([0.025, 0.975]) * se
        )
        np.testing.assert_allclose(cb(), expected, rtol=1e-4)
    H = model.cb_at_interval([5, 9], 3, on="Hf")
    np.testing.assert_allclose(
        model.cb_at_interval([5, 9], 3), np.exp(-H[:, ::-1])
    )
    np.testing.assert_allclose(
        model.cb_at_interval([5, 9], 3, on="ff"), 1 - np.exp(-H)
    )
    life = model.at_interval(3)
    np.testing.assert_array_equal(life.cb([5, 9], on="Hf"), H)
    np.testing.assert_array_equal(
        life.quantile_cb(0.2), model.quantile_cb_at_interval(0.2, 3)
    )
    np.testing.assert_array_equal(life.mean_cb(), model.mean_cb_at_interval(3))


@pytest.mark.parametrize(
    "name",
    [
        "alpha",
        "beta",
        "b",
        "theta",
        "p",
        "ageing_rate",
        "quantile",
        "mean",
        "effect on the mean",
        "effect on a quantile",
        "Hf",
        "Hf of the effective age",
    ],
)
def test_a_likelihood_ratio_bound_is_where_the_deviance_is_critical(
    fitted, data, name
):
    """The likelihood, maximised with the quantity held at each end of its
    interval, is lower than the fit's by half the critical value."""
    model, log_lik, free = fitted
    if name not in quantities(model):
        pytest.skip(f"no {name} in this fit")
    cb, value = quantities(model)[name]
    critical = stats.chi2.ppf(0.9, 1)
    at = np.log(model.params[:free])
    best = log_lik(model.params)
    assert best == pytest.approx(model.log_likelihood, abs=1e-8)
    spread = np.sqrt(np.diag(model.covariance()))[:free] / model.params[:free]
    spread = np.minimum(np.abs(spread), 0.3)
    for bound in cb(method="lr", alpha_ci=0.1):
        if bound in (0, np.inf):
            # p fitted too, and theta = 0 not ruled out (below)
            assert free == 4 and lowest_theta(data) < critical
            continue

        def off(w, bound=bound):
            here = value(to_params(model, at + spread * w, free))
            return np.log(here / bound)

        found = [
            optimize.minimize(
                lambda w: -log_lik(to_params(model, at + spread * w, free)),
                np.full(free, start),
                method="SLSQP",
                constraints=dict(type="eq", fun=off),
                options=dict(ftol=1e-13, maxiter=1000),
            )
            for start in (0.05, -0.5, 0.5)
        ]
        least = min(r.fun for r in found if abs(off(r.x)) < 1e-6)
        assert 2 * (best + least) == pytest.approx(critical, rel=2e-3)


def lowest_theta(data):
    """Twice what the log-likelihood falls by at ``theta = 0``, from the
    power fit's: there the rate is ``s^p``, with a scale to match."""
    x, services, c = data
    gaps = [np.diff([0.0, *w, t]) for w, t in zip(services, x)]
    last = np.array([g[-1] for g in gaps])

    def cost(u):
        alpha, beta, p = np.exp(u)
        v = np.array([np.sum(g ** (p + 1)) for g in gaps]) / (p + 1)
        life = stats.weibull_min(beta, scale=alpha)
        return -np.sum(
            np.where(c == 0, life.logpdf(v) + p * np.log(last), life.logsf(v))
        )

    low = min(
        optimize.minimize(
            cost,
            np.log([20.0, 3.0, p]),
            method="Nelder-Mead",
            options=dict(maxiter=4000, maxfev=4000),
        ).fun
        for p in (0.3, 1.0)
    )
    model = WEIBULL.fit(x, services, c, rate="power")
    return 2 * (model.log_likelihood + low)


def test_a_one_sided_bound_is_an_end_of_a_two_sided_one(fitted):
    model = fitted[0]
    for name, (cb, _) in quantities(model).items():
        for how in ("wald", "lr"):
            both = cb(method=how, alpha_ci=0.2)
            np.testing.assert_allclose(
                [
                    cb(method=how, alpha_ci=0.1, bound=side)
                    for side in ("lower", "upper")
                ],
                both,
                rtol=2e-4,
                err_msg=f"{name} {how}",
            )


def test_bootstrap_bounds_are_of_the_refits(data):
    """Each refit is the fit to the items drawn, with their services."""
    from surpyval.univariate._service_ageing_bounds import refit_bounds

    x, services, c = data
    model = WEIBULL.fit(x, services, c)
    kw = dict(method="bootstrap", n_boot=40, random_state=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interval = model.param_cb("b", **kw)
        wide = model.interval_effect_cb(1, than=4, **kw)
        mean = model.mean_cb_at_interval(3, **kw)
        fits = refit_bounds(model).refits(40, 5).fits
    for fit in fits[:5]:
        drawn = np.repeat(np.arange(fit._data.x.size), fit._data.n.astype(int))
        assert drawn.size == x.size
        again = WEIBULL.fit(
            fit._data.x[drawn],
            [fit._data.services[j] for j in drawn],
            fit._data.c[drawn],
        )
        np.testing.assert_allclose(fit.params, again.params, rtol=1e-4)
    draws = np.array([f.params[-1] for f in fits])
    assert draws.min() <= interval[0] < model.params[-1] < interval[1]
    assert interval[1] <= draws.max()
    assert wide[0] < model.interval_effect(1, than=4) < wide[1]
    means = [f.mean_at_interval(3) for f in fits]
    assert min(means) <= mean[0] < model.mean_at_interval(3) < mean[1]
    assert mean[1] <= max(means)


def test_the_bounds_of_a_mean_that_can_be_infinite():
    """A log-logistic life has no finite mean at a shape of 1 or less: the
    mean has an upper bound where the data rule such a shape out (at 95%
    here), and none where they do not (at 99.9%)."""
    fitter = sp.ServiceAgeing(sp.LogLogistic)
    every = np.repeat([1.0, 3.0], 20)
    x = fitter.from_params([10, 1.4, 0.1]).random(40, every, random_state=4)
    model = fitter.fit(x, [np.arange(e, d, e) for e, d in zip(every, x)])
    mean = model.mean_at_interval(3)
    with warnings.catch_warnings():
        # (past the 99% that the bounds are tested to)
        warnings.simplefilter("ignore")
        for level, ruled_out in ((0.05, True), (0.001, False)):
            of = {"method": "lr", "alpha_ci": level}
            assert (model.param_cb("beta", **of)[0] > 1) == ruled_out
            low, high = model.mean_cb_at_interval(3, **of)
            assert 0 < low < mean < high
            assert np.isfinite(high) == ruled_out


def test_what_has_no_bound_says_what_to_use():
    days, changes = vases()
    model = WEIBULL.fit(days, changes)
    with pytest.raises(MissingBound, match="mean_cb_at_interval"):
        model.mean_cb()
    with pytest.raises(MissingBound, match="quantile_cb_at_interval"):
        model.quantile_cb(0.1)
    with pytest.raises(ValueError, match="closed-form"):
        model.param_cb("b", method="exact")
    with pytest.raises(ValueError, match="Unknown parameter 'k'"):
        model.param_cb("k")
    held = WEIBULL.fit(days, changes, rate="power", fixed={"p": 2})
    for how in ("wald", "lr", "bootstrap", "bca"):
        assert held.param_cb("p", method=how).tolist() == [2.0, 2.0]


def test_a_restricted_mean_has_its_interval(data):
    x, services, c = data
    model = WEIBULL.fit(x, services, c)
    life = model.at_interval(2)
    out = life.rmst(12.0)
    assert out["rmst"] == pytest.approx(life.mean(tau=12.0))
    assert 0 < out["lower"] < out["rmst"] < out["upper"] < 12
    # its standard error against the spread of the mean over draws of the
    # parameters
    rng = np.random.default_rng(9)
    drawn = rng.multivariate_normal(model.params, model.covariance(), 600)
    spread = np.std(
        [WEIBULL.from_params(q).at_interval(2).mean(tau=12.0) for q in drawn]
    )
    assert out["se"] == pytest.approx(spread, rel=0.1)
