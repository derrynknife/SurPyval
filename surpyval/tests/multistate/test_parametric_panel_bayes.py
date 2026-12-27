"""Bayesian fits of the parametric panel multi-state models
(``ParametricPanelMultiState.fit_bayes`` and its regression's)."""

import numpy as np
import pytest
from scipy import integrate, stats

import surpyval as sp
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.multistate.panel_bayes import (
    BayesianPanelMultiState,
    BayesianPanelMultiStateRegression,
)

between = sp.prior.between
TWO = dict(
    x=[0, 2, 4, 6, 0, 2, 4, 0, 2, 4, 6, 0, 2, 0, 2, 4],
    s=["ok"] * 3
    + ["worn"]
    + ["ok"] * 2
    + ["worn"]
    + ["ok"] * 4
    + ["ok", "worn"]
    + ["ok"] * 2
    + ["worn"],
    i=[1] * 4 + [2] * 3 + [3] * 4 + [4] * 2 + [5] * 3,
    transitions=[("ok", "worn")],
    dist=sp.Exponential,
)
CHAIN = [("ok", "worn"), ("worn", "failed")]


def chain(units, seed, z=False, step=1.0):
    """Units seen every ``step`` until they fail or at 6 visits: Weibull
    (8, 1.5) to wear, then exponential, mean 3, to failure."""
    rng = np.random.default_rng(seed)
    x, s, i, Z = [], [], [], []
    for u in range(units):
        zu = float(u % 2)
        worn = 8.0 * rng.weibull(1.5) * np.exp(-0.5 * zu * z)
        failed = worn + rng.exponential(3.0)
        for t in range(6):
            state = "ok" if t < worn else "worn" if t < failed else "failed"
            x.append(t * step)
            s.append(state)
            i.append(u)
            Z.append(zu)
            if state == "failed":
                break
    out = dict(x=x, s=s, i=i, transitions=CHAIN)
    if z:
        out["Z"] = np.array(Z)[:, None]
    return out


VISITS = chain(60, 11)


# -- against closed forms and other references -------------------------------
def test_one_rate_against_the_integral():
    # stays give exp(-2 q), moves 1 - exp(-2 q): 7 and 4 of them
    model = ParametricPanelMultiState.fit_bayes(
        **TWO, priors={"failure_rate": sp.Gamma.from_params([3.0, 20.0])}
    )
    assert type(model) is BayesianPanelMultiState and model.method == "grid"

    def density(q):
        return q**2 * np.exp(-20.0 * q - 2 * q * 7) * (-np.expm1(-2 * q)) ** 4

    def share(at):
        return integrate.quad(density, 0, at, epsabs=0, epsrel=1e-11)[0]

    total = share(5.0)
    lo, hi = model.param_cri(("ok", "worn"), "failure_rate")
    assert share(lo) / total == pytest.approx(0.025, abs=1e-4)
    assert share(hi) / total == pytest.approx(0.975, abs=1e-4)
    # P(ok at 3) = exp(-3 q): its interval is the rate's, carried over
    assert np.allclose(
        model.occupancy_cri(3.0, "ok"), np.exp([-3 * hi, -3 * lo]), rtol=1e-3
    )
    mean = (
        integrate.quad(lambda q: np.exp(-3 * q) * density(q), 0, 5.0)[0]
        / total
    )
    assert model.occupancy(3.0, "ok") == pytest.approx(mean, rel=1e-4)


def test_two_rates_against_a_dense_grid():
    # the likelihood written out: a chain's transition probabilities over
    # gaps of 1, and a 1200 x 1200 grid in the log rates
    data = chain(60, 11)
    model = ParametricPanelMultiState.fit_bayes(
        **data,
        dist=sp.Exponential,
        priors={
            ("ok", "worn"): {"failure_rate": between(0.02, 0.5)},
            ("worn", "failed"): {"failure_rate": between(0.1, 1.0)},
        },
    )
    s, i = np.array(data["s"]), np.array(data["i"])
    same = i[1:] == i[:-1]
    pairs = list(zip(s[:-1][same], s[1:][same]))
    a, b = np.meshgrid(
        np.linspace(np.log(0.01), np.log(0.6), 1200),
        np.linspace(np.log(0.03), np.log(3.0), 1201),
        indexing="ij",
    )
    q, r = np.exp(a), np.exp(b)
    move = q * (np.exp(-q) - np.exp(-r)) / (r - q)
    P = {
        ("ok", "ok"): np.exp(-q),
        ("ok", "worn"): move,
        ("ok", "failed"): 1 - np.exp(-q) - move,
        ("worn", "worn"): np.exp(-r),
        ("worn", "failed"): -np.expm1(-r),
    }
    lp = sum(pairs.count(k) * np.log(v) for k, v in P.items())
    z90 = 1.6448536269514722
    for phi, lo, hi in ((a, 0.02, 0.5), (b, 0.1, 1.0)):
        m = 0.5 * (np.log(lo) + np.log(hi))
        sd = (np.log(hi) - np.log(lo)) / (2 * z90)
        lp = lp - 0.5 * ((phi - m) / sd) ** 2
    w = np.exp(lp - lp.max())
    for axis, phi, pair in ((1, a[:, 0], CHAIN[0]), (0, b[0], CHAIN[1])):
        cdf = np.cumsum(w.sum(axis=axis))
        exact = np.exp(np.interp([0.025, 0.975], cdf / cdf[-1], phi))
        got = model.param_cri(pair, "failure_rate")
        # within 3% of the interval's width (2,048 reweighted draws)
        assert np.all(np.abs(got - exact) < 0.03 * (exact[1] - exact[0]))


# -- the peak, the unit of time ----------------------------------------------
def test_the_peak_without_priors_is_the_fit():
    model = ParametricPanelMultiState.fit_bayes(**VISITS, dist=sp.Exponential)
    assert not model.default_priors and model.method == "laplace"
    assert np.allclose(model.diagnostics["mode"], model.mle.params, rtol=1e-4)


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_the_unit_of_time_changes_nothing(clock):
    k = 8760.0
    a, b = (
        ParametricPanelMultiState.fit_bayes(
            **chain(60, 11, step=unit),
            clock=clock,
            priors={
                "alpha": between(1 * unit, 40 * unit),
                "beta": between(0.4, 4),
            },
        )
        for unit in (1.0, k)
    )
    scale = np.array([k, 1.0, k, 1.0])
    assert np.allclose(a.params * scale, b.params, rtol=1e-4)
    assert np.allclose(
        a.occupancy_cri([1.0, 4.0], "worn"),
        b.occupancy_cri([1.0 * k, 4.0 * k], "worn"),
        rtol=1e-4,
    )


# -- the regression ----------------------------------------------------------
def test_the_regression_and_its_default_priors():
    data = chain(80, 5, z=True)
    model = ParametricPanelMultiStateRegression.fit_bayes(
        **data, model=sp.ExponentialPH
    )
    assert type(model) is BayesianPanelMultiStateRegression
    assert sorted(model.default_priors) == [
        "ok -> worn: z0",
        "worn -> failed: z0",
    ]
    assert "2.5 over the covariate's standard deviation" in (
        model.default_priors["ok -> worn: z0"]
    )
    lo, hi = model.occupancy_cri([1.0, 3.0], [1.0], "worn").T
    at = model.occupancy([1.0, 3.0], [1.0], "worn")
    assert np.all((0 < lo) & (lo < at) & (at < hi) & (hi < 1))
    P = model.transition_probabilities(2.0, [1.0])
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.isnan(model.occupancy(1.0, [np.nan], "worn"))


def test_the_regression_against_a_long_run():
    # the likelihood written out (constant rates, gaps of 1, a covariate
    # of 0 or 1), and 200,000 draws of a wide Student t weighted by the
    # posterior: an independent reference (its effective size is checked)
    data = chain(80, 5, z=True)
    model = ParametricPanelMultiStateRegression.fit_bayes(
        **data, model=sp.ExponentialPH
    )
    s, i = np.array(data["s"]), np.array(data["i"])
    z = data["Z"][:, 0]
    same = i[1:] == i[:-1]
    counts = {}
    for key in zip(z[:-1][same], s[:-1][same], s[1:][same]):
        counts[key] = counts.get(key, 0) + 1
    centre = np.array([np.log(0.15), 0.0, np.log(0.35), 0.0])
    spread = np.array([0.35, 0.5, 0.4, 0.6])
    draws = stats.t(4).rvs((200_000, 4), random_state=1785)
    phi = centre + spread * draws
    lp = -np.sum(stats.t(4).logpdf(draws), axis=1)
    # the default priors: Normal(0, 2.5 / sd) over the gaps' covariates
    sd = np.std(z[:-1][same])
    for k in (1, 3):
        lp += stats.norm.logpdf(phi[:, k], 0.0, 2.5 / sd)
    for level in (0.0, 1.0):
        q = np.exp(phi[:, 0] + level * phi[:, 1])
        r = np.exp(phi[:, 2] + level * phi[:, 3])
        move = q * (np.exp(-q) - np.exp(-r)) / (r - q)
        P = {
            ("ok", "ok"): np.exp(-q),
            ("ok", "worn"): move,
            ("ok", "failed"): 1 - np.exp(-q) - move,
            ("worn", "worn"): np.exp(-r),
            ("worn", "failed"): -np.expm1(-r),
        }
        for pair, value in P.items():
            lp += counts.get((level, *pair), 0) * np.log(value)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    assert 1 / np.sum(w**2) > 5_000
    for k, name in enumerate(model.parameter_names):
        order = np.argsort(phi[:, k])
        exact = np.interp(
            [0.025, 0.5, 0.975], np.cumsum(w[order]), phi[order, k]
        )
        got = model.posterior.quantile(name, [0.025, 0.5, 0.975])
        got = np.log(got) if k in (0, 2) else got
        # within 4% of the 95% interval's width (2,048 reweighted draws)
        assert np.all(np.abs(got - exact) < 0.04 * (exact[2] - exact[0])), name


def test_the_draws_grid_is_accurate_away_from_the_centre():
    # every draw is solved on the grid of the posterior medians: against
    # each draw's own grid, at the fitted models' accuracy
    model = ParametricPanelMultiState.fit_bayes(
        **VISITS, priors={"alpha": between(1, 40), "beta": between(0.4, 4)}
    )
    x = [1.0, 4.0, 10.0]
    values, _ = model._values("P", np.array(x), None, None)
    for d in range(0, 1000, 125):
        own = model.target.with_params(model.posterior.points[d])
        for b, state in enumerate(model.states):
            assert np.allclose(
                values[d, :, b], own.occupancy(x, state), atol=1e-6
            )


def test_a_coefficient_run_off_does_not_disagree_with_its_prior():
    # no unit with z = 1 was seen to fail, so the coefficient's estimate
    # runs off; the visits allow a hazard ratio near 1 as well
    model = ParametricPanelMultiStateRegression.fit_bayes(
        x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
        Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok"]
        + ["worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
        i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        transitions=CHAIN,
        model=sp.ExponentialPH,
        priors={"failure_rate": between(0.05, 2), "z0": between(-2, 2)},
    )
    assert model.mle.params[3] < -10
    assert not model.diagnostics["prior_conflict"]


# -- criteria, saving, the results' shape ------------------------------------
def test_criteria_saving_and_refused_checks(tmp_path):
    priors = {"alpha": between(1, 40), "beta": between(0.4, 4)}
    for clock in ("forward", "reset"):
        model = ParametricPanelMultiState.fit_bayes(
            **VISITS, clock=clock, priors=priors
        )
        theta = model.mle.params
        units = model.target.unit_log_lik(theta)
        assert (units @ model.target.unit_counts())[0] == pytest.approx(
            -model.target.neg_ll(theta), rel=1e-12
        )
        assert np.isfinite(model.waic().elpd)
        assert model.loo().elpd == pytest.approx(model.waic().elpd, abs=1.0)
        again = sp.from_dict(model.to_dict())
        assert type(again) is type(model)
        assert np.array_equal(again.params, model.params)
        assert np.allclose(
            again.occupancy_cri([1.0, 4.0], "failed"),
            model.occupancy_cri([1.0, 4.0], "failed"),
            rtol=1e-10,
        )
        assert repr(again) == repr(model)
    with pytest.raises(ValueError, match="no posterior predictive check"):
        model.ppc()
    with pytest.raises(ValueError, match="No transition"):
        model.param_cri(("ok", "failed"), "beta")
    with pytest.raises(ValueError, match="has no parameter 'gamma'"):
        model.param_cri(("ok", "worn"), "gamma")


def test_an_earlier_fits_data_are_the_prior():
    first, second = chain(40, 1), chain(40, 2)
    both = {
        k: first[k] + second[k] if k != "i" else None for k in ("x", "s", "i")
    }
    both["i"] = first["i"] + [u + 40 for u in second["i"]]
    old = ParametricPanelMultiState.fit(**first, dist=sp.Exponential)
    new = ParametricPanelMultiState.fit_bayes(
        **second, dist=sp.Exponential, priors=sp.prior.from_fit(old)
    )
    pooled = ParametricPanelMultiState.fit_bayes(
        **both, transitions=CHAIN, dist=sp.Exponential
    )
    assert np.allclose(new.params, pooled.params, rtol=1e-3)


# -- what is refused, and its words ------------------------------------------
def test_weibull_transitions_need_priors():
    with pytest.raises(ValueError) as err:
        ParametricPanelMultiState.fit_bayes(**VISITS)
    message = str(err.value)
    assert "without a proper prior" in message
    assert "ok -> worn: alpha" in message and "worn -> failed: beta" in message
    assert (
        "priors={('ok', 'worn'): {'alpha': surpyval.prior.between(low, high)}}"
        in message
    )


@pytest.mark.parametrize(
    "s, transitions, words",
    [
        # back and forth: an exchange too fast to see
        (
            ["a", "a", "b", "a", "a", "b", "b", "a"],
            [("a", "b"), ("b", "a")],
            "a unit can come back to 'a'",
        ),
        # c is reached without a -> c
        (
            ["a", "a", "b", "b", "a", "b", "b", "c"],
            [("a", "b"), ("b", "c"), ("a", "c")],
            "nothing seen needs this move",
        ),
        # no unit seen in b at two visits running
        (
            ["a", "a", "b", "c", "a", "a", "b", "c"],
            [("a", "b"), ("b", "c")],
            "no unit was seen in 'b' at two visits running",
        ),
    ],
)
def test_a_flat_rate_the_visits_do_not_hold_is_refused(s, transitions, words):
    visits = dict(
        x=[0, 1, 2, 3] * 2,
        s=s,
        i=[1] * 4 + [2] * 4,
        transitions=transitions,
        dist=sp.Exponential,
    )
    with pytest.raises(ValueError, match=words):
        ParametricPanelMultiState.fit_bayes(**visits)


def test_a_rate_at_0_is_fitted_with_a_prior():
    # a -> c is never needed, and its rate's maximum is at 0
    visits = dict(
        x=[0, 1, 2, 3] * 3,
        s=["a", "a", "b", "b", "a", "b", "b", "c", "a", "a", "a", "b"],
        i=[1] * 4 + [2] * 4 + [3] * 4,
        transitions=[("a", "b"), ("b", "c"), ("a", "c")],
        dist=sp.Exponential,
    )
    with pytest.raises(ValueError, match="hazard of a -> c runs to 0"):
        ParametricPanelMultiState.fit_bayes(**visits)
    prior = sp.Gamma.from_params([1.5, 20.0])
    # the other two rates may be flat, but nine gaps leave the posterior so
    # skewed that the draws from heavier tails disagree (against 40,000
    # draws of another sampler, the interval refused has a limit 0.57
    # posterior standard deviations off, at a Pareto k of 0.66)
    with pytest.raises(ValueError, match="two sets of draws") as err:
        ParametricPanelMultiState.fit_bayes(
            **visits, priors={("a", "c"): {"failure_rate": prior}}
        )
    assert "method='grid' (some minutes)" in str(err.value)
    others = {"failure_rate": between(0.1, 2)}
    model = ParametricPanelMultiState.fit_bayes(
        **visits,
        priors={
            ("a", "b"): others,
            ("b", "c"): others,
            ("a", "c"): {"failure_rate": prior},
        },
    )
    assert model.mle.maximum == "no finite maximum"
    lo, hi = model.param_cri(("a", "c"), "failure_rate")
    assert not model.diagnostics["prior_conflict"]
    # above 0, and pulled below the prior by units that did not make it
    assert 0 < lo and hi < prior.qf(0.975)


def test_a_rate_at_0_against_a_prior_it_rules_out():
    # 40 units seen in a for 10 visits, and a prior near 3 a visit: the
    # fit's 0 is outside it, and so is everything the visits allow
    visits = dict(
        x=list(range(11)) * 40,
        s=(["a"] * 10 + ["b"]) * 40,
        i=np.repeat(np.arange(40), 11),
        transitions=[("a", "b"), ("b", "c"), ("a", "c")],
        dist=sp.Exponential,
    )
    priors = {
        ("a", "c"): {"failure_rate": between(2, 4)},
        ("b", "c"): {"failure_rate": between(0.1, 1)},
    }
    with pytest.warns(UserWarning, match="disagree with the prior"):
        ParametricPanelMultiState.fit_bayes(**visits, priors=priors)


def test_exact_moves_need_a_prior():
    visits = dict(TWO, obstype=["panel"] * 3 + ["exact"] + ["panel"] * 12)
    with pytest.raises(ValueError, match="exactly timed moves"):
        ParametricPanelMultiState.fit_bayes(**visits)


def test_priors_that_name_nothing_are_refused():
    with pytest.raises(ValueError, match="has no parameter 'gamma'"):
        ParametricPanelMultiState.fit_bayes(
            **VISITS, priors={("ok", "worn"): {"gamma": between(1, 2)}}
        )
    with pytest.raises(ValueError, match="mixes causes|mixes"):
        ParametricPanelMultiState.fit_bayes(
            **VISITS,
            priors={("ok", "worn"): None, "beta": between(1, 2)},
        )
    with pytest.raises(ValueError, match="joint prior on the transition"):
        ParametricPanelMultiState.fit_bayes(
            **VISITS,
            priors=sp.prior.on_quantities(
                B10=between(1, 4), beta=between(1, 3)
            ),
        )


def test_a_posterior_too_far_from_normal_is_refused():
    # two moves in all, and priors that say almost nothing: the Laplace
    # draws cannot be reweighted, and there is no interval
    visits = dict(
        x=[0, 1, 2, 3] * 3,
        s=["ok", "ok", "ok", "worn", "ok", "ok", "worn", "worn"] + ["ok"] * 4,
        i=[1] * 4 + [2] * 4 + [3] * 4,
        transitions=[("ok", "worn")],
    )
    wide = {"alpha": between(1e-3, 1e6), "beta": between(0.01, 100)}
    with pytest.raises(ValueError) as err:
        ParametricPanelMultiState.fit_bayes(**visits, priors=wide)
    message = str(err.value)
    assert "No credible interval can be trusted" in message
    assert "above 0.7" in message and "method='grid'" in message


def test_the_constant_intensity_models_name_the_same_model():
    from surpyval.multistate import PanelMultiState, PanelMultiStateRegression

    same = "ParametricPanelMultiState"
    for model in (PanelMultiState, PanelMultiStateRegression):
        with pytest.raises(ValueError, match=f"For the same model.*{same}"):
            model.fit_bayes([0, 1], ["a", "b"], [1, 1])
    fit = PanelMultiState.fit(**{k: v for k, v in TWO.items() if k != "dist"})
    twin = ParametricPanelMultiState.fit(**TWO)
    assert np.allclose(fit.params, twin.params, rtol=1e-5)


def test_the_draws_given_are_the_second_set():
    # diagnostics["second_pareto_k"] and "ess" are of the draws kept
    model = ParametricPanelMultiState.fit_bayes(**VISITS, dist=sp.Exponential)
    w, d = model.posterior.weights, model.diagnostics
    assert d["ess"] == pytest.approx(1 / np.sum(w**2), rel=1e-9)
    assert d["second_pareto_k"] != d["pareto_k"]
    said = f"exact posterior (Pareto k {d['second_pareto_k']:.2f}"
    assert said in repr(model)
