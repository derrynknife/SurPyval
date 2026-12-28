"""Likelihood-ratio bounds solved directly with a share that failed at 0
(``surpyval/univariate/_direct_zeros.py``; Theorem 4 of
``docs/proofs/direct_lr_bounds.rst``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

import surpyval as sp
import surpyval.univariate._direct_lr as direct
import surpyval.univariate._direct_zeros as zeros
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.regression._likelihood_ratio import lr_search

CRIT = 3.841458820694124
LAWS = ["Weibull", "LogNormal", "LogLogistic"]


def units(seed=0, n=40, k=0):
    """Failures, running units and ranges, and a fifth that failed at 0."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, k))
    x = 10 * rng.weibull(2, n) * np.exp(-0.3 * Z.sum(axis=1))
    x[rng.random(n) < 0.2] = 0
    x[:2] = [0, 5.0]
    x = np.column_stack([x, x])
    c = ((rng.random(n) < 0.25) & (x[:, 0] > 0)).astype(int)
    ranges = (c == 0) & (x[:, 0] > 0) & (rng.random(n) < 0.3)
    x[ranges] *= [0.8, 1.2]
    c[ranges] = 2
    return x, Z, c, 1 + np.arange(n) % 2


def fitted(law, k=0, seed=0, **more):
    x, Z, c, n = units(seed, k=k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if k:
            fitter = getattr(sp, law + "ZeroInflated")
            return fitter.fit(x, Z, c=c, n=n, **more)
        return getattr(sp, law).fit(x, c=c, n=n, zi=True, **more)


def solved(model):
    if not isinstance(model, sp.Parametric):
        return lr_search(model, True).solved()
    model._ensure_surv_data()
    searches = model._lr_extended()
    return zeros.zeros_of_model(
        model, searches.params, searches._lr_full_neg_ll
    )


def asks(model, k):
    Z = ([[0.4] * k],) if k else ()
    names = list(model.parameter_names) if k else [*model.param_map]
    return {
        "sf": lambda m: m.cb([4.0], *Z, on="sf", method="lr"),
        "ff": lambda m: m.cb([9.0], *Z, on="ff", method="lr", alpha_ci=0.3),
        "Hf": lambda m: m.cb([9.0], *Z, on="Hf", method="lr", bound="upper"),
        "quantile": lambda m: m.quantile_cb([0.8], *Z, method="lr"),
        **{
            name: lambda m, name=name: m.param_cb(name, method="lr")
            for name in names
        },
    }


@pytest.mark.parametrize(
    "law, k", [*((law, 0) for law in LAWS), ("Weibull", 2)]
)
def test_the_searches_give_the_same(law, k, monkeypatch):
    model = fitted(law, k)
    assert solved(model) is not None
    ours = {what: ask(model) for what, ask in asks(model, k).items()}
    monkeypatch.setattr(direct, "_LEAST_CRIT", np.inf)
    for what, ask in asks(model, k).items():
        theirs = ask(fitted(law, k))
        np.testing.assert_allclose(ours[what], theirs, 2e-6, err_msg=what)


# -- against a likelihood and a search of the test's own ----------------------


def _own_ends(x, c, n, y, goal=None):
    """The least and the greatest of the hazard at ``exp(y)`` of a LogNormal
    with zeros, over ``(mu, log sigma, log odds)``."""
    low, high = np.log(np.maximum(x, 1e-300)).T
    zero = x[:, 0] == 0

    def nll(v):
        s = np.exp(v[1])
        a, b = (low - v[0]) / s, (high - v[0]) / s
        each = np.where(
            c == 1,
            norm.logsf(a),
            norm.logpdf(a) - np.log(s),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            each = np.where(c == 2, np.log(norm.cdf(b) - norm.cdf(a)), each)
        each = np.where(
            zero, -np.logaddexp(0, -v[2]), each - np.logaddexp(0, v[2])
        )
        return -float(n @ each)

    def hazard(v):
        z = (y - v[0]) / np.exp(v[1])
        return float(np.logaddexp(0, v[2]) - norm.logsf(z))

    top = minimize(nll, [2.0, -0.5, -1.0], method="BFGS", tol=1e-11)
    level = top.fun + 0.5 * CRIT
    out = []
    rng = np.random.default_rng(1)
    for way in (1.0, -1.0):
        found = []
        for _ in range(12):
            end = minimize(
                lambda v: way * hazard(v),
                top.x + 0.4 * rng.normal(size=3),
                constraints={"type": "ineq", "fun": lambda v: level - nll(v)},
                method="SLSQP",
                options={"ftol": 1e-13, "maxiter": 300},
            )
            if nll(end.x) <= level + 1e-7:
                found.append(hazard(end.x))
        out.append(min(found) if way > 0 else max(found))
    return out


@pytest.mark.parametrize("t", [1.0, 6.0, 20.0])
def test_the_ends_are_those_of_a_search_written_apart(t):
    for seed in range(3):
        x, _, c, n = units(seed)
        found = fitted("LogNormal", seed=seed).cb([t], on="Hf", method="lr")
        own = _own_ends(x, c, n, np.log(t))
        np.testing.assert_allclose(np.ravel(found), own, rtol=1e-5)


def test_the_ends_are_fenced_in():
    """What none is beyond is on the far side of the end, and next to it."""
    model = fitted("Weibull", 2)
    found = solved(model)
    for crit in (0.1, CRIT, 40.0):
        for t in (0.1, 5.0, 30.0):
            y = np.array([np.log(t)])
            lines = found._lines(y, np.array([[0.4, -1.0]]))
            figure = found._figure(*(v[0] for v in lines), crit=crit)
            top = figure.f(np.zeros((1, 2)))[0][0]
            least, below, _ = zeros._least(figure)
            most, above, _ = zeros._greatest(figure)
            assert below <= least < top < most <= above
            assert least - below <= 1e-7 * (top - least)
            assert above - most <= 1e-7 * (most - top)
            # No member that is looked at is beyond either
            angles = np.linspace(-np.pi, np.pi, 200)
            members = figure.ends(angles, 1.0)[1]
            values = figure.f(figure.at(members))[0]
            assert np.all((values >= below) & (values <= above))


@pytest.mark.parametrize("k", [0, 1])
def test_a_quantile_is_where_the_bound_on_the_hazard_gets_there(k):
    model = fitted("Weibull", k)
    Z = ([[0.4] * k],) if k else ()
    for p in (0.3, 0.6, 0.95):
        low, high = np.ravel(model.quantile_cb([p], *Z, method="lr"))
        f = [
            np.ravel(model.cb([t], *Z, on="ff", method="lr"))
            for t in (low, high)
        ]
        if low == 0:
            # (the share at 0 can be as much)
            assert f[0][1] >= p
        else:
            assert f[0][1] == pytest.approx(p, rel=1e-6)
        assert f[1][0] == pytest.approx(p, rel=1e-6)


def test_a_quantile_that_can_be_0():
    """Where the share at 0 can be as much as is asked for."""
    model = fitted("Weibull")
    upper = float(model.param_cb("f0", method="lr")[1])
    p = 0.5 * (model.f0 + upper)
    low, high = np.ravel(model.quantile_cb([p], method="lr"))
    assert low == 0 and 0 < high < np.inf


def test_before_at_and_after_the_start():
    model = fitted("Weibull")
    share = np.ravel(model.param_cb("f0", method="lr"))
    found = solved(model).band(
        np.array([-1.0, 0.0, np.inf]), np.zeros((3, 0)), "ff", CRIT, (1, 1)
    )
    np.testing.assert_allclose(found[0], [0, share[0], 1], rtol=1e-9)
    np.testing.assert_allclose(found[1], [0, share[1], 1], rtol=1e-9)


def test_covariates_far_from_0_change_nothing():
    x, Z, c, n = units(3, k=1)
    fits = [
        sp.WeibullZeroInflated.fit(x, Z + far, c=c, n=n) for far in (0, 20)
    ]
    for ask in (
        lambda m, z: m.cb([6.0], [[z]], on="sf", method="lr"),
        lambda m, z: m.quantile_cb([0.7], [[z]], method="lr"),
        lambda m, z: m.param_cb("f0_coef_0", method="lr"),
    ):
        np.testing.assert_allclose(ask(fits[1], 20.4), ask(fits[0], 0.4), 1e-6)


def test_other_fits_are_left_to_the_searches():
    x, Z, c, n = units(0, k=1)
    late = np.where(c == 0, 0, c)
    late[5] = -1
    x[5] = 6.0
    kinds = {
        "found failed": lambda: sp.Weibull.fit(x, c=late, n=n, zi=True),
        "held": lambda: fitted("Weibull", fixed={"beta": 2.0}),
        "a law of another form": lambda: fitted("Gamma"),
        "a limited share too": lambda: fitted("Weibull", lfp=True),
        "a law of the user's own": lambda: Mine("Mine").fit(
            units()[0], c=units()[2], zi=True
        ),
        "covariates on the spread": lambda: sp.WeibullZeroInflated.fit(
            x[6:],
            Z[6:],
            c=c[6:],
            covariates={"alpha": [0], "beta": [0], "f0": [0]},
        ),
    }

    class Mine(Weibull_):
        pass

    for what, fit in kinds.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit()
        assert solved(model) is None, what


def test_a_likelihood_that_is_not_the_pages_is_refused():
    model = fitted("Weibull")
    model._ensure_surv_data()
    s = model._lr_extended()
    assert zeros.zeros_of_model(model, s.params, s._lr_full_neg_ll)
    for other in (
        lambda v: s._lr_full_neg_ll(v) + 0.01 * v[1] ** 2,
        lambda v: s._lr_full_neg_ll(v) + 0.01 * v[2],
    ):
        assert zeros.zeros_of_model(model, s.params, other) is None
