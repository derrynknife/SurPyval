"""``param_cb`` of the four parametric multi-state models: the bounds on
one transition's parameter.

Where every move's time is known the likelihood is a product of one factor
a transition, so a bound is that of the transition's own times, checked
against the distribution fitted to them alone and, for an Exponential,
against its closed form. A fit to states seen at visits is checked against
this file's own likelihood (the matrix exponential of the rates) searched
by a general optimiser.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm

from surpyval import Exponential, ExponentialPH, Weibull, WeibullPH
from surpyval.multistate import (
    ParametricMultiState,
    ParametricMultiStateRegression,
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.tests._ratio_reference import furthest
from surpyval.tests.multistate.test_parametric_panel_cycles import (
    STATES,
    TM,
    _markov_visits,
)


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


@pytest.fixture(scope="module")
def spells():
    """80 units, each leaving ``well`` once for ``ill`` or ``dead`` (or
    still there at 12)."""
    rng = np.random.default_rng(1)
    ill, dead = 10 * rng.weibull(2, 80), 15 * rng.weibull(1.5, 80)
    x = np.minimum(np.minimum(ill, dead), 12)
    to = np.where(ill < dead, "ill", "dead").astype(object)
    to[x == 12] = None
    return x, to, np.full(80, "well", dtype=object)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("method", ["wald", "lr"])
def test_a_transition_s_own_times(spells, method, bound):
    # the likelihood of alpha and beta of well -> ill is that of the times
    # spent well, right censored where the move was another
    x, to, state = spells
    model = ParametricMultiState.fit(x, to, state, dist=Weibull)
    alone = Weibull.fit(x, c=(to != "ill").astype(int))
    for name in ("alpha", "beta"):
        got = model.param_cb(
            f"well -> ill: {name}", alpha_ci=0.1, bound=bound, method=method
        )
        want = alone.param_cb(name, alpha_ci=0.1, bound=bound, method=method)
        np.testing.assert_allclose(got, np.atleast_1d(want), rtol=1e-6)
        assert got.shape == ((2,) if bound == "two-sided" else (1,))


def test_an_exponential_rate_in_closed_form(spells):
    x, to, state = spells
    model = ParametricMultiState.fit(x, to, state, dist=Exponential)
    d, total = np.sum(to == "dead"), x.sum()
    rate = d / total
    wald = model.param_cb("well -> dead: failure_rate")
    np.testing.assert_allclose(
        wald, rate * np.exp(norm.ppf([0.025, 0.975]) / np.sqrt(d)), rtol=1e-6
    )

    def past(r):
        # the Poisson deviance of a constant rate
        return 2 * (r * total - d - d * np.log(r * total / d)) - chi2.ppf(
            0.95, 1
        )

    lr = model.param_cb("well -> dead: failure_rate", method="lr")
    want = [brentq(past, rate / 9, rate), brentq(past, rate, rate * 9)]
    np.testing.assert_allclose(lr, want, rtol=1e-6)


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_a_regression_s_coefficient(spells, method):
    x, to, state = spells
    Z = np.random.default_rng(2).normal(size=(80, 1))
    model = ParametricMultiStateRegression.fit(
        x, Z, to, state, model=WeibullPH
    )
    alone = WeibullPH.fit(x, Z, c=(to != "ill").astype(int))
    own = alone.parameter_names[-1]
    got = model.param_cb("well -> ill: z0", method=method)
    np.testing.assert_allclose(
        got, alone.param_cb(own, method=method), rtol=1e-6
    )


def _moves(visits):
    seen = np.zeros((3, 3))
    for unit in np.unique(visits["i"]):
        path = [STATES.index(a) for a in visits["s"][visits["i"] == unit]]
        for a, b in zip(path[:-1], path[1:]):
            seen[a, b] += 1
    return seen


def _visits_neg_ll(seen):
    """The negative log-likelihood of constant rates, of the numbers of
    moves ``seen`` between visits one unit of time apart."""

    def neg_ll(rates):
        Q = np.zeros((3, 3))
        for (a, b), q in zip(TM.transitions, rates):
            Q[STATES.index(a), STATES.index(b)] = q
        P = expm(Q - np.diag(Q.sum(axis=1)))
        k = seen > 0
        return -np.sum(seen[k] * np.log(np.maximum(P[k], 1e-300)))

    return neg_ll


def test_visits_against_an_independent_search():
    visits = _markov_visits(60, 3)
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **visits, transitions=TM, dist=Exponential
        )
    )
    neg_ll = _visits_neg_ll(_moves(visits))
    rates = np.asarray(model.params)
    for k, name in enumerate(model.parameter_names):
        got = model.param_cb(name, alpha_ci=0.1, method="lr")
        want = [
            furthest(
                neg_ll,
                rates,
                [(0, None)] * 4,
                lambda r, k=k: r[k],
                chi2.ppf(0.9, 1),
                side,
            )
            for side in (-1, 1)
        ]
        # (a rate the data do not separate from 0: the reference comes to
        # 0 on a log scale, and stops short of it)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_a_wald_bound_of_a_joint_fit():
    # on the log of a rate, from the whole likelihood's curvature
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **_markov_visits(60, 3), transitions=TM, dist=Exponential
        )
    )
    rate, se = model.params[0], np.sqrt(model.covariance()[0, 0])
    np.testing.assert_allclose(
        model.param_cb(model.parameter_names[0]),
        rate * np.exp(norm.ppf([0.025, 0.975]) * se / rate),
        rtol=1e-10,
    )


def test_a_rate_running_to_0():
    # healthy -> dead runs to 0 on these visits: the likelihood-ratio set
    # starts there, and no large-sample error exists
    visits = _markov_visits(20, 7)
    model = _quiet(
        lambda: ParametricPanelMultiState.fit(
            **visits, transitions=TM, dist=Exponential
        )
    )
    name = "healthy -> dead: failure_rate"
    neg_ll = _visits_neg_ll(_moves(visits))
    top = neg_ll(model.params)

    def past(rate):
        held = [
            minimize(
                lambda r: neg_ll([r[0], rate, r[1], r[2]]),
                np.array([0.3, 0.15, 0.25]) * scale,
                method="L-BFGS-B",
                bounds=[(0, None)] * 3,
                options={"ftol": 1e-14, "gtol": 1e-9},
            ).fun
            for scale in (0.6, 1.0, 1.6)
        ]
        return 2 * (min(held) - top) - chi2.ppf(0.95, 1)

    got = model.param_cb(name, method="lr")
    want = brentq(past, 1e-6, 1.0, xtol=1e-10)
    assert got[0] == 0
    np.testing.assert_allclose(got[1], want, rtol=1e-4)
    with pytest.warns(RuntimeWarning, match="Wald confidence bound"):
        assert np.all(np.isnan(model.param_cb(name)))


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_transition_some_resamples_leave_out(method):
    # 3 of 40 units die: about one resample in twenty has no death, and
    # its rate of dying is 0
    rng = np.random.default_rng(0)
    x = rng.exponential(1.0, 40)
    to = np.array(["ill"] * 37 + ["dead"] * 3, dtype=object)
    state = np.full(40, "well", dtype=object)
    model = ParametricMultiState.fit(x, to, state, dist=Exponential)
    got = _quiet(
        lambda: model.param_cb(
            "well -> dead: failure_rate",
            bound="lower",
            alpha_ci=0.01,
            method=method,
            n_boot=200,
            random_state=1,
        )
    )
    assert got == 0
    # a Weibull has no parameter without a death: such a refit is left out,
    # and counted
    model = ParametricMultiState.fit(x, to, state, dist=Weibull)
    with pytest.warns(UserWarning, match="4 of the 60 bootstrap refits put"):
        got = model.param_cb(
            "well -> dead: alpha", method=method, n_boot=60, random_state=1
        )
    assert np.all(np.isfinite(got)) and got[0] < model.params[0] < got[1]


def test_the_bootstrap_is_the_percentiles_of_the_refits(spells):
    x, to, state = spells
    model = ParametricMultiState.fit(x, to, state, dist=Exponential)
    got = model.param_cb(
        "well -> ill: failure_rate",
        method="bootstrap",
        n_boot=100,
        random_state=3,
    )
    fits = [f.model for f in model._boot_refits[(100, 3)].fits]
    draws = [m.models[("well", "ill")].params[0] for m in fits]
    # (the (n + 1) p-th smallest: Davison and Hinkley 1997, section 5.2.2)
    np.testing.assert_allclose(
        got, np.quantile(draws, [0.025, 0.975], method="weibull")
    )


def test_an_aliased_coefficient(spells):
    x, to, state = spells
    z = np.random.default_rng(2).normal(size=80)
    model = _quiet(
        lambda: ParametricMultiStateRegression.fit(
            x, np.c_[z, 2 * z], to, state, model=ExponentialPH
        )
    )
    for method in ("wald", "lr", "bootstrap", "bca"):
        with pytest.warns(UserWarning, match="not estimated"):
            got = model.param_cb("well -> ill: z1", method=method)
        assert np.all(np.isnan(got))


def test_a_panel_regression_s_coefficient():
    # its likelihood-ratio bounds are where the deviance, the model's
    # likelihood with the coefficient held, reaches the quantile
    visits = _markov_visits(40, 5)
    z = (visits["i"] % 2).astype(float)
    model = _quiet(
        lambda: ParametricPanelMultiStateRegression.fit(
            visits["x"],
            z[:, None],
            visits["s"],
            visits["i"],
            transitions=TM,
            model=ExponentialPH,
        )
    )
    halves = [
        _visits_neg_ll(_moves({k: v[z == g] for k, v in visits.items()}))
        for g in (0.0, 1.0)
    ]
    rate = [
        model.parameter_names.index(f"{a} -> {b}: failure_rate")
        for a, b in TM.transitions
    ]
    slope = [k + 1 for k in rate]

    def neg_ll(p):
        p = np.asarray(p)
        return halves[0](p[rate]) + halves[1](p[rate] * np.exp(p[slope]))

    est = np.asarray(model.params)
    j = slope[0]
    name = model.parameter_names[j]
    got = _quiet(lambda: model.param_cb(name, alpha_ci=0.1, method="lr"))
    ranges = [(0, None), (None, None)] * 4
    want = [
        furthest(neg_ll, est, ranges, lambda p: p[j], chi2.ppf(0.9, 1), side)
        for side in (-1, 1)
    ]
    np.testing.assert_allclose(got, want, rtol=1e-3)
    wald = model.param_cb(name, alpha_ci=0.1)
    assert wald[0] < est[j] < wald[1]


def test_what_is_refused(spells):
    x, to, state = spells
    model = ParametricMultiState.fit(x, to, state, dist=Weibull)
    with pytest.raises(ValueError, match="expected one of"):
        model.param_cb("beta")
    with pytest.raises(ValueError, match="'method' must be one of"):
        model.param_cb("well -> ill: beta", method="score")
    back = ParametricMultiState.from_dict(model.to_dict())
    np.testing.assert_array_equal(
        back.param_cb("well -> ill: beta"),
        model.param_cb("well -> ill: beta"),
    )
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="use method='wald'"):
            back.param_cb("well -> ill: beta", method=method)
