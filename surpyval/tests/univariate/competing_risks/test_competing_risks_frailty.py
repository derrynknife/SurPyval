"""``CompetingRisksFrailty``: cause-specific proportional hazards with one
gamma frailty per group on every cause's hazard.

Checked against things computed another way: the group likelihood by
numerical integration over the frailty, the single-event shared frailty
with one cause, the regression per cause without frailty, and data
simulated from a known truth. Every seed, size and tolerance was fixed
before the result was seen.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, gamma, norm

import surpyval
from surpyval import (
    CompetingRisksFrailty,
    Exponential,
    Gamma,
    LogLogistic,
    LogNormal,
    Normal,
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
    SurpyvalData,
    Weibull,
    WeibullFrailty,
)
from surpyval.tests._ratio_reference import furthest

TRUTH = {
    "damage: alpha": 20.0,
    "damage: beta": 1.0,
    "damage: coef_0": -0.4,
    "wear: alpha": 10.0,
    "wear: beta": 2.0,
    "wear: coef_0": 0.7,
    "theta": 0.6,
}


def simulate(seed, groups, size, theta=0.6, censor=15.0, entry=0.0):
    """Lives of ``groups`` groups of ``size``; ``entry`` the largest
    delayed entry, each unit drawn again until it survives to its own (the
    ``entry_selects="units"`` sampling)."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(groups), size)
    u = np.ones(groups)
    if theta > 0:
        u = rng.gamma(1 / theta, theta, groups)
    u = u[label]
    Z = rng.binomial(1, 0.5, (label.size, 1)).astype(float)
    tl = rng.uniform(0, entry, label.size)
    out = np.zeros((2, label.size))
    todo = np.arange(label.size)
    while todo.size:
        E = rng.exponential(size=(2, todo.size)) / u[todo]
        z = Z[todo, 0]
        out[0, todo] = 20 * E[0] * np.exp(0.4 * z)
        out[1, todo] = 10 * np.sqrt(E[1] * np.exp(-0.7 * z))
        todo = todo[out[:, todo].min(axis=0) <= tl[todo]]
    t = out.min(axis=0)
    e = np.where(out[0] < out[1], "damage", "wear").astype(object)
    e[t > censor] = None
    data = {"x": np.minimum(t, censor), "Z": Z, "e": e, "groups": label}
    if entry:
        data["tl"] = tl
    return data


@pytest.fixture(scope="module")
def data():
    return simulate(11, 40, 5)


@pytest.fixture(scope="module")
def model(data):
    return CompetingRisksFrailty.fit(**data)


@pytest.fixture(scope="module")
def entered():
    return simulate(12, 40, 5, entry=4.0)


# -- the likelihood ---------------------------------------------------------


def _by_integration(params, data, selects=None):
    """The negative log-likelihood, each group's integral over its frailty
    by quadrature, the hazards written out."""
    a1, b1, c1, a2, b2, c2, theta = params
    x, z = data["x"], data["Z"][:, 0]
    tl = data.get("tl", np.zeros(x.size))

    def cumulative(t):
        return (
            np.exp(c1 * z) * (t / a1) ** b1 + np.exp(c2 * z) * (t / a2) ** b2
        )

    hazard = np.where(
        data["e"] == "damage",
        np.exp(c1 * z) * b1 / a1 * (x / a1) ** (b1 - 1),
        np.exp(c2 * z) * b2 / a2 * (x / a2) ** (b2 - 1),
    )
    failed = np.array([k is not None for k in data["e"]])
    s, s0 = cumulative(x), cumulative(tl)
    density = gamma(1 / theta, scale=theta).pdf
    total = 0.0
    for g in np.unique(data["groups"]):
        own = data["groups"] == g
        rates = hazard[own & failed]
        H, A = s[own].sum(), s0[own].sum()

        def inside(u, rates=rates, H=H, A=A):
            after = H - A if selects == "units" else H
            return density(u) * np.prod(u * rates) * np.exp(-u * after)

        def at_risk(u, A=A):
            return density(u) * np.exp(-u * A)

        def integral(f):
            return sum(
                quad(f, low, high, epsabs=0, epsrel=1e-11, limit=200)[0]
                for low, high in ((0, 0.5), (0.5, 3), (3, 60))
            )

        total += np.log(integral(inside))
        if selects == "groups":
            total -= np.log(integral(at_risk))
    return -total


@pytest.mark.parametrize("selects", [None, "groups", "units"])
def test_the_likelihood_is_the_integral_over_the_frailty(
    selects, data, entered
):
    rows = data if selects is None else entered
    model = CompetingRisksFrailty.fit(**rows, entry_selects=selects)
    assert model.maximum == ("not proven" if selects else "verified")
    np.testing.assert_allclose(
        model.neg_ll(), _by_integration(model.params, rows, selects), rtol=1e-9
    )
    away = model.params * np.array([1.2, 0.9, 1.3, 0.8, 1.1, 0.7, 1.4])
    np.testing.assert_allclose(
        model._lik.neg_ll(away),
        _by_integration(away, rows, selects),
        rtol=1e-9,
    )
    assert model.neg_ll() < model._lik.neg_ll(away)


@pytest.mark.parametrize("selects", [None, "groups", "units"])
def test_one_cause_is_the_shared_frailty_model(selects, data, entered):
    rows = dict(data if selects is None else entered)
    failed = np.array([k is not None for k in rows.pop("e")])
    e = np.where(failed, "any", None)
    ours = CompetingRisksFrailty.fit(e=e, **rows, entry_selects=selects)
    theirs = WeibullFrailty.fit(
        c=(~failed).astype(int), **rows, entry_selects=selects
    )
    np.testing.assert_allclose(ours.neg_ll(), theirs.neg_ll(), rtol=1e-10)
    np.testing.assert_allclose(ours.params, theirs.params, rtol=1e-5)
    np.testing.assert_allclose(
        ours.covariance(), theirs.covariance(), rtol=1e-3, atol=1e-6
    )
    t = [2.0, 6.0, 11.0]
    for of in ({}, {"group": 3}, {"frailty": 1.7}):
        np.testing.assert_allclose(
            ours.cif(t, [1], "any", **of), theirs.ff(t, [1], **of), rtol=1e-5
        )


def test_without_frailty_it_is_a_regression_per_cause(data, model):
    each = ParametricCompetingRisksRegression.fit(
        data["x"], data["Z"], data["e"]
    )
    params = np.r_[each.params, 0.0]
    np.testing.assert_allclose(
        model._lik.neg_ll(params), each.neg_ll(), rtol=1e-11
    )
    limit = model.with_params(params)
    t = [0.5, 5.0, 14.0, np.inf]
    for cause in ("damage", "wear"):
        np.testing.assert_allclose(
            limit.cif(t, [1], cause), each.cif(t, [1], cause), rtol=1e-9
        )
    # and it is approached, not jumped to: the error is of order theta
    near = model.with_params([*each.params, 1e-6])
    np.testing.assert_allclose(
        near.cif(t, [1], "wear"), each.cif(t, [1], "wear"), rtol=1e-5
    )


def test_a_variance_of_zero():
    """Groups more alike than chance: every group holds the same lives, so
    the likelihood falls as theta leaves 0."""
    x = np.tile([2.0, 4.0, 5.0, 7.0, 9.0, 12.0], 8)
    e = np.tile(["a", "b", "a", "b", "a", "b"], 8)
    groups = np.repeat(np.arange(8), 6)
    with pytest.warns(UserWarning, match="estimated at its boundary 0"):
        model = CompetingRisksFrailty.fit(x, None, e, groups=groups)
    assert model.theta == 0
    assert set(model.frailties.values()) == {1.0}
    each = ParametricCompetingRisks.fit(x, e)
    np.testing.assert_allclose(model.params[:-1], each.params, rtol=1e-5)
    np.testing.assert_allclose(model.neg_ll(), each.neg_ll(), rtol=1e-10)
    cov = model.covariance()
    assert np.isnan(cov[-1]).all() and np.isfinite(cov[:-1, :-1]).all()
    # (the terms between causes are 0 without the frailty, and here to the
    # accuracy of a numerical Hessian: a relative tolerance cannot take 0)
    np.testing.assert_allclose(
        cov[:-1, :-1], each.covariance(), rtol=1e-3, atol=1e-6
    )
    with pytest.warns(UserWarning, match="method='lr'"):
        assert np.isnan(model.param_cb("theta")).all()
    low, high = model.param_cb("theta", method="lr")
    assert low == 0 < high < np.inf
    lower, upper = model.cb(6.0, event="a")
    assert lower < model.cif(6.0, event="a") < upper


def test_recovery_from_a_known_truth():
    model = CompetingRisksFrailty.fit(**simulate(21, 400, 5))
    assert model.parameter_names == list(TRUTH)
    z = (model.params - list(TRUTH.values())) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5), z
    each = ParametricCompetingRisksRegression.fit(
        **{k: v for k, v in simulate(21, 400, 5).items() if k != "groups"}
    )
    assert 2 * (each.neg_ll() - model.neg_ll()) > 50


def test_recovery_with_delayed_entry():
    rows = simulate(22, 400, 5, entry=5.0)
    model = CompetingRisksFrailty.fit(**rows, entry_selects="units")
    z = (model.params - list(TRUTH.values())) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5), z
    assert model.entry_selects == "units" and "units" in repr(model)
    assert CompetingRisksFrailty.fit(**rows).entry_selects == "groups"


def test_the_covariance_is_the_inverse_curvature(model):
    from scipy.optimize import approx_fprime

    def slope(v):
        return np.array(
            [
                (
                    model._lik.neg_ll(v + h * row)
                    - model._lik.neg_ll(v - h * row)
                )
                / (2 * h)
                for h, row in zip(1e-4 * np.abs(model.params), np.eye(v.size))
            ]
        )

    steps = 1e-4 * np.abs(model.params)
    H = np.array(
        [
            approx_fprime(model.params, lambda v, j=j: slope(v)[j], steps)
            for j in range(7)
        ]
    )
    np.testing.assert_allclose(
        np.sqrt(np.diag(np.linalg.inv(H))), model.standard_errors(), rtol=2e-2
    )


# -- the predictions --------------------------------------------------------


@pytest.mark.parametrize(
    "of", [{}, {"group": 3}, {"frailty": 1.7}, {"frailty": 0}]
)
def test_the_incidences_sum_to_the_failure_probability(model, of):
    t = np.array([0.0, 0.01, 1.0, 6.0, 30.0, 1e4, np.inf])
    total = sum(model.cif(t, [1], k, **of) for k in model.causes)
    np.testing.assert_allclose(total, model.ff(t, [1], **of), atol=1e-10)
    np.testing.assert_allclose(total + model.sf(t, [1], **of), 1, atol=1e-10)
    if of != {"frailty": 0}:
        whole = sum(
            model.probability_of_cause([1], k, **of) for k in model.causes
        )
        np.testing.assert_allclose(whole, 1, atol=1e-10)


@pytest.mark.parametrize("theta", [1e-13, 1e-8, 1e-3, 5.0, 25.0])
def test_the_incidences_at_other_parameters(model, theta):
    t = np.array([1e-6, 0.1, 1.0, 10.0, 1e3, 1e8, np.inf])
    for base in ([20, 1, -0.4, 10, 2, 0.7], [1, 0.3, 0, 1e4, 6, 0]):
        m = model.with_params([*base, theta])
        total = sum(m.cif(t, [1], k) for k in m.causes)
        np.testing.assert_allclose(total, m.ff(t, [1]), atol=1e-9)


def test_an_eventual_incidence_past_the_floats_is_warned_of(model):
    """With a variance of 500 a fraction of the units has not failed by
    the largest float."""
    m = model.with_params([20, 1, -0.4, 10, 2, 0.7, 500.0])
    with pytest.warns(RuntimeWarning, match="the first at inf"):
        m.probability_of_cause([1], "wear")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        total = sum(m.cif([1.0, 1e8], [1], k) for k in m.causes)
    np.testing.assert_allclose(total, m.ff([1.0, 1e8], [1]), atol=1e-9)


def test_the_marginal_is_the_mean_of_the_conditional(model):
    density = gamma(1 / model.theta, scale=model.theta).pdf

    def mean(f):
        return sum(
            quad(lambda u: density(u) * f(u).item(), *ends, epsrel=1e-10)[0]
            for ends in ((0, 0.5), (0.5, 3), (3, 40))
        )

    for t in (2.0, 9.0):
        for k in model.causes:
            np.testing.assert_allclose(
                model.cif(t, [1], k),
                mean(lambda u, k=k: model.cif(t, [1], k, frailty=u)),
                rtol=1e-8,
            )
            np.testing.assert_allclose(
                model.iif(t, [1], k),
                mean(lambda u, k=k: model.iif(t, [1], k, frailty=u)),
                rtol=1e-8,
            )
        np.testing.assert_allclose(
            model.sf(t, [1]),
            mean(lambda u: model.sf(t, [1], frailty=u)),
            rtol=1e-8,
        )


def test_the_marginal_incidence_is_not_of_independent_causes(model):
    """The causes' marginal hazards, each with the frailty integrated out
    on its own and then taken as independent, give another incidence; the
    simulated proportion decides between them."""
    truth = model.with_params([20, 1, -0.4, 10, 2, 0.7, 1.5])
    rng = np.random.default_rng(31)
    u = rng.gamma(1 / 1.5, 1.5, 400_000)
    first, second = rng.exponential(size=(2, u.size)) / u
    damage, wear = 20 * first, 10 * np.sqrt(second)
    seen = np.mean((wear < damage) & (wear <= 15))
    se = np.sqrt(seen * (1 - seen) / u.size)
    ours = truth.cif(15.0, [0], "wear").item()
    assert abs(ours - seen) < 4 * se

    def apart(t):
        a, b = t / 20, (t / 10) ** 2
        return (
            (t / 50)
            * (1 + 1.5 * b) ** (-1 / 1.5 - 1)
            * (1 + 1.5 * a) ** (-1 / 1.5)
        )

    assert abs(quad(apart, 0, 15)[0] - seen) > 20 * se


@pytest.mark.parametrize(
    "dist", [Weibull, Exponential, Gamma, LogNormal, LogLogistic]
)
def test_every_baseline(data, dist):
    model = CompetingRisksFrailty.fit(
        **data, distribution={"wear": Weibull, "damage": dist}
    )
    proven = dist in (Weibull, Exponential)
    assert model.maximum == ("verified" if proven else "not proven")
    for of in ({}, {"frailty": 0.6}):
        for k in model.causes:
            area = sum(
                quad(lambda t: model.iif(t, [1], k, **of).item(), *ends)[0]
                for ends in ((0, 1), (1, 8))
            )
            np.testing.assert_allclose(
                model.cif(8.0, [1], k, **of), area, rtol=1e-6
            )
    q = model.qf([0.1, 0.5, 0.95], [1])
    np.testing.assert_allclose(model.ff(q, [1]), [0.1, 0.5, 0.95], rtol=1e-7)


def test_hazards_and_their_names(model):
    t, z = [1.0, 7.0], [1]
    parts = sum(model.hf(t, z, k) for k in model.causes)
    np.testing.assert_allclose(parts, model.hf(t, z), rtol=1e-12)
    np.testing.assert_allclose(
        model.df(t, z), model.hf(t, z) * model.sf(t, z), rtol=1e-12
    )
    for name in ("sf", "ff", "Hf", "df"):
        with pytest.raises(ValueError, match="takes no event"):
            getattr(model, name)(t, z, "wear")
    with pytest.raises(ValueError, match="Unknown cause"):
        model.cif(t, z, "rust")
    with pytest.raises(ValueError, match="not both"):
        model.cif(t, z, "wear", group=3, frailty=1.0)
    with pytest.raises(ValueError, match="not a group of the fit"):
        model.sf(t, z, group="nowhere")
    with pytest.raises(ValueError, match="0 or more"):
        model.sf(t, z, frailty=-1)


def test_a_group_is_at_its_posterior_mean(data, model):
    own = data["groups"] == 3
    H = -np.log(model.sf(data["x"][own], data["Z"][own], frailty=1)).sum()
    D = sum(k is not None for k in data["e"][own])
    mean = (D + 1 / model.theta) / (H + 1 / model.theta)
    np.testing.assert_allclose(model.frailties[3], mean, rtol=1e-10)
    np.testing.assert_allclose(
        model.cif(5.0, [1], "wear", group=3),
        model.cif(5.0, [1], "wear", frailty=mean),
        rtol=1e-10,
    )


# -- the data ---------------------------------------------------------------


def test_row_order_labels_and_counts(data, model):
    order = np.random.default_rng(3).permutation(data["x"].size)
    shuffled = {k: v[order] for k, v in data.items()}
    again = CompetingRisksFrailty.fit(**shuffled)
    np.testing.assert_array_equal(again.params, model.params)
    twice = {k: np.repeat(v, 2, axis=0) for k, v in data.items()}
    np.testing.assert_allclose(
        CompetingRisksFrailty.fit(**twice).params,
        CompetingRisksFrailty.fit(**data, n=np.full(200, 2)).params,
        rtol=1e-5,
    )


def test_surpyval_data_keeps_the_groups_beside_their_rows(data):
    """``SurpyvalData`` sorts its rows; ``groups`` given beside it are in
    the order the rows were given (they were read in the sorted order)."""
    c = np.array([int(k is None) for k in data["e"]])
    held = SurpyvalData(data["x"], c)
    for fit in (
        lambda x, c: WeibullFrailty.fit(x, c=c, groups=data["groups"]),
        lambda x, c: CompetingRisksFrailty.fit(
            x, data["Z"], data["e"], c, groups=data["groups"]
        ),
    ):
        np.testing.assert_allclose(
            fit(held, None).params, fit(data["x"], c).params, rtol=1e-6
        )


def test_groups_of_one_unit_warn(data):
    with pytest.warns(UserWarning, match="one unit") as seen:
        CompetingRisksFrailty.fit(
            data["x"], data["Z"], data["e"], groups=np.arange(200)
        )
    assert any("baselines" in str(w.message) for w in seen)


def test_a_missing_group_or_covariate_drops_the_row(data):
    Z, groups = data["Z"].copy(), data["groups"].astype(float)
    Z[4], groups[9] = np.nan, np.nan
    keep = ~np.isin(np.arange(200), [4, 9])
    with pytest.warns(UserWarning):
        ours = CompetingRisksFrailty.fit(
            data["x"], Z, data["e"], groups=groups
        )
    left = CompetingRisksFrailty.fit(**{k: v[keep] for k, v in data.items()})
    np.testing.assert_allclose(ours.params, left.params, rtol=1e-8)


def test_an_aliased_covariate(data, model):
    both = dict(data, Z=np.column_stack([data["Z"], 2 * data["Z"]]))
    with pytest.warns(UserWarning, match=r"column\(s\) 1 of Z"):
        ours = CompetingRisksFrailty.fit(**both)
    assert ours.aliased.tolist() == [1] and ours.k == model.k
    np.testing.assert_allclose(ours.neg_ll(), model.neg_ll(), rtol=1e-10)
    np.testing.assert_allclose(
        ours.cif(5.0, [1, 2], "wear"), model.cif(5.0, [1], "wear"), rtol=1e-5
    )
    lower, upper = ours.cb(5.0, [1, 2], "wear")
    assert lower < upper


def test_what_is_refused(data):
    fit = CompetingRisksFrailty.fit
    x, Z, e, g = (data[k] for k in ("x", "Z", "e", "groups"))
    with pytest.raises(ValueError, match="groups is required"):
        fit(x, Z, e)
    with pytest.raises(ValueError, match="left- or interval-censored"):
        fit(x, Z, e, np.where(np.arange(200) == 0, -1, 0), groups=g)
    window = np.column_stack([x, x + 1])
    with pytest.raises(ValueError, match="left- or interval-censored"):
        fit(window, Z, np.full(200, "a"), np.full(200, 2), groups=g)
    with pytest.raises(ValueError):  # a masked cause
        fit(x, Z, e, np.zeros(200), groups=g)
    with pytest.raises(ValueError, match="without the frailty"):
        fit(x, Z, e, groups=g, distribution=Normal)
    with pytest.raises(ValueError, match="no row failed"):
        fit(
            x,
            Z,
            e,
            groups=g,
            distribution={"wear": Weibull, "damage": Weibull, "rust": Weibull},
        )
    with pytest.raises(ValueError, match="entry_selects"):
        fit(x, Z, e, groups=g, entry_selects="units")
    with pytest.raises(ValueError, match="failed|censored"):
        fit(x, Z, np.full(200, None), groups=g)
    with pytest.raises(ValueError, match="init"):
        fit(x, Z, e, groups=g, init=[1.0])


def test_fit_from_df(data, model):
    df = pd.DataFrame(
        {"t": data["x"], "why": data["e"], "site": data["groups"]}
    ).assign(load=data["Z"][:, 0])
    ours = CompetingRisksFrailty.fit_from_df(
        df, "t", "why", "site", Z_cols="load"
    )
    np.testing.assert_allclose(ours.params, model.params, rtol=1e-8)
    assert "wear: load" in ours.parameter_names
    formula = CompetingRisksFrailty.fit_from_df(
        df, "t", "why", "site", formula="load"
    )
    new = pd.DataFrame({"load": [1.0]})
    np.testing.assert_allclose(
        formula.cif(5.0, new, "wear"), model.cif(5.0, [1], "wear"), rtol=1e-6
    )


def test_saved_and_restored(data, model):
    ours = CompetingRisksFrailty.fit(
        **data, distribution={"wear": LogNormal, "damage": Exponential}
    )
    for m in (model, ours):
        back = surpyval.from_dict(m.to_dict())
        np.testing.assert_array_equal(back.params, m.params)
        np.testing.assert_array_equal(
            back.cif([5.0], [1], "wear", group=3),
            m.cif([5.0], [1], "wear", group=3),
        )
        np.testing.assert_array_equal(
            back.cb(5.0, [1], "wear"), m.cb(5.0, [1], "wear")
        )
        assert back.aic() == m.aic() and back.bic() == m.bic()
        with pytest.raises(ValueError, match="refit"):
            back.param_cb("theta", method="lr")
        with pytest.raises(ValueError, match="refit"):
            back.cb(5.0, [1], "wear", method="bootstrap")


# -- the bounds -------------------------------------------------------------


def test_the_likelihood_ratio_interval_is_where_the_profile_says(model):
    """Each end's deviance, the other parameters searched again here."""
    from scipy.optimize import minimize
    from scipy.stats import chi2

    j = model.parameter_names.index("wear: coef_0")
    for end in model.param_cb("wear: coef_0", method="lr"):
        rest = [i for i in range(7) if i != j]
        logged = np.array([0, 1, 3, 4, 6])

        def fun(v, end=end):
            full = np.empty(7)
            full[rest], full[j] = v, end
            full[logged] = np.exp(full[logged])
            return model._lik.neg_ll(full)

        start = model.params.copy()
        start[logged] = np.log(start[logged])
        best = minimize(fun, start[rest], method="BFGS").fun
        np.testing.assert_allclose(
            2 * (best - model.neg_ll()), chi2.ppf(0.95, 1), rtol=1e-3
        )


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap"])
def test_the_bounds_contain_the_estimate(model, method):
    of = {"method": method, "n_boot": 40, "random_state": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, est in zip(model.parameter_names, model.params):
            lower, upper = model.param_cb(name, **of)
            assert lower < est < upper
        for on in ("sf", "ff", "Hf"):
            est = getattr(model, on)(5.0, [1])
            lower, upper = model.cb(5.0, [1], on=on, **of)
            assert lower < est < upper
        lower, upper = model.cb(5.0, [1], "wear", frailty=1.5, **of)
        assert lower < model.cif(5.0, [1], "wear", frailty=1.5) < upper


def _written_out(params, frailty=None, z=1.0):
    """The all-cause cumulative hazard and the rate of failures from wear,
    for the population or at one frailty."""
    a1, b1, c1, a2, b2, c2, theta = params

    def s(t):
        return (
            np.exp(c1 * z) * (t / a1) ** b1 + np.exp(c2 * z) * (t / a2) ** b2
        )

    def Hf(t):
        return (
            np.log1p(theta * s(t)) / theta
            if frailty is None
            else (frailty * s(t))
        )

    def rate(t):
        own = np.exp(c2 * z) * b2 / a2 * (t / a2) ** (b2 - 1)
        if frailty is None:
            return own * (1 + theta * s(t)) ** (-1 / theta - 1)
        return own * frailty * np.exp(-frailty * s(t))

    return Hf, rate


def _median(params, frailty=None):
    Hf, _ = _written_out(params, frailty)
    return brentq(lambda t: Hf(t) - np.log(2), 1e-6, 1e4, xtol=1e-13)


@pytest.mark.parametrize("frailty", [None, 1.5])
def test_wald_bounds_of_a_quantile_and_a_rate(model, frailty):
    """The delta method on the log, by differences of the functions written
    out."""
    at, cov = model.params, model.covariance()
    for value, got in (
        (_median, model.quantile_cb(0.5, [1], frailty=frailty)),
        (
            lambda q, u: _written_out(q, u)[1](6.0),
            model.iif_cb(6.0, [1], "wear", frailty=frailty),
        ),
    ):
        steps = 1e-5 * np.maximum(np.abs(at), 0.1)
        g = [
            (np.log(value(at + d, frailty)) - np.log(value(at - d, frailty)))
            / (2 * d.max())
            for d in np.diag(steps)
        ]
        se = np.sqrt(np.array(g) @ cov @ g)
        z = norm.ppf(0.975) * np.array([-1, 1])
        want = value(at, frailty) * np.exp(z * se)
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("frailty", [None, 1.5])
def test_a_ratio_bound_of_a_quantile_is_the_curve_s_turned_round(
    model, frailty
):
    ends = model.quantile_cb([0.1, 0.5], [1], method="lr", frailty=frailty)
    of = {"on": "ff", "method": "lr", "frailty": frailty}
    for p, (soon, late) in zip((0.1, 0.5), ends):
        assert soon < model.qf(p, [1], frailty=frailty) < late
        most = model.cb(soon, [1], bound="upper", alpha_ci=0.025, **of)
        least = model.cb(late, [1], bound="lower", alpha_ci=0.025, **of)
        np.testing.assert_allclose([most, least], p, rtol=1e-4)


def test_a_ratio_bound_of_a_rate_is_its_extreme_over_the_region(model):
    lik = model._lik

    def neg_ll(params):
        return float(lik.neg_ll(np.asarray(params, dtype=float)))

    bounds = model._parameter_bounds()
    want = [
        furthest(
            neg_ll,
            model.params,
            bounds,
            lambda q: np.log(_written_out(q)[1](6.0)),
            chi2.ppf(0.95, 1),
            side,
            starts=2,
        )
        for side in (-1, 1)
    ]
    got = model.iif_cb(6.0, [1], "wear", method="lr")
    np.testing.assert_allclose(np.log(got), want, atol=1e-4)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_bootstrap_bounds_of_a_quantile_and_a_rate(model, method):
    of = {"method": method, "n_boot": 40, "random_state": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        times = model.quantile_cb([0.1, 0.5], [1], **of)
        rates = model.iif_cb([3.0, 6.0], [1], "wear", **of)
        # (of the same refits as the curve's)
        curve = model.cb(times[1, 0], [1], on="ff", **of)
    for ends, est in (
        (times, model.qf([0.1, 0.5], [1])),
        (rates, model.iif([3.0, 6.0], [1], "wear")),
    ):
        assert np.all((ends[:, 0] < est) & (est < ends[:, 1]))
    if method == "bootstrap":
        np.testing.assert_allclose(curve[1], 0.5, rtol=0.02)


def test_the_shapes_and_ends_of_a_quantile_s_bounds(model):
    assert model.quantile_cb(0.1, [[0], [1]]).shape == (2, 2)
    assert model.quantile_cb([0.1, 0.2], [1], bound="upper").shape == (2,)
    assert model.iif_cb([], [1], "wear").shape == (0, 2)
    ends = model.quantile_cb([0.0, 0.1, 1.0], [1])
    assert np.isnan(ends[[0, 2]]).all() and np.isfinite(ends[1]).all()
    # a unit of frailty 0 never fails, whatever the parameters
    never = model.quantile_cb(0.1, [1], frailty=0)
    np.testing.assert_array_equal(never, [np.inf, np.inf])
    np.testing.assert_array_equal(
        model.iif_cb(5.0, [1], "wear", frailty=0), [0.0, 0.0]
    )
    with pytest.raises(ValueError, match="event"):
        model.iif_cb(5.0, [1])


def test_a_group_has_no_bound(model):
    for call in (
        lambda **of: model.cb(5.0, [1], "wear", **of),
        lambda **of: model.quantile_cb(0.1, [1], **of),
        lambda **of: model.iif_cb(5.0, [1], "wear", **of),
    ):
        with pytest.raises(ValueError, match="frailty="):
            call(group=3)


def test_a_resample_without_a_cause(data):
    """A cause seen in two groups only is missing from some resamples: its
    incidence is 0 there, and its parameters have no estimate."""
    e = data["e"].copy()
    e[(e == "damage")] = "wear"
    e[[0, 1, 6, 7]] = "rare"
    model = CompetingRisksFrailty.fit(
        data["x"], None, e, groups=data["groups"]
    )
    of = {"method": "bootstrap", "n_boot": 40, "random_state": 2}
    with pytest.warns(UserWarning):
        lower, upper = model.cb(10.0, event="rare", **of)
    assert lower == 0 < upper < 1
    with pytest.warns(UserWarning, match="bootstrap refits had no failure"):
        model.param_cb("rare: alpha", **of)
    with pytest.warns(UserWarning):
        lower, upper = model.iif_cb(10.0, event="rare", **of)
        first = model.quantile_cb(0.5, **of)
    assert lower == 0 < upper < 1
    assert first[0] < model.qf(0.5) < first[1]


def _all_late():
    """Six groups of four, each with a row that entered late, few enough
    that hazards of any size are inside the 99% likelihood region."""
    from surpyval.tests.conformance.registry_fixtures import (
        entry_grouped_cr_data,
    )

    return entry_grouped_cr_data()


def test_a_likelihood_region_with_no_end():
    """With ``entry_selects="groups"`` and a late entry in every group the
    likelihood levels off as all the hazards grow: past that deviance the
    cumulative hazard has no upper bound, and the search's last point is
    not one."""
    from scipy.optimize import minimize

    model = CompetingRisksFrailty.fit(**_all_late())
    lik, logged = model._lik, model._lik.positive()

    def deviance(u, log_alpha=-6.0):
        """At a scale of cause a's baseline of ``exp(-6)``."""
        full = np.r_[log_alpha, u]
        full[logged] = np.exp(np.clip(full[logged], -300, 300))
        with np.errstate(all="ignore"):
            nll = lik.neg_ll(full)
        return 2 * (nll - model.neg_ll()) if np.isfinite(nll) else 1e9

    start = np.r_[0.7, 0.9, -5.0, 0.6, 1.0, 0.0]
    best = minimize(
        deviance,
        start,
        method="Nelder-Mead",
        options={"maxiter": 9000, "maxfev": 9000, "adaptive": True},
    ).fun
    limit = model._limit_deviance()
    np.testing.assert_allclose(limit, best, rtol=1e-3)
    assert chi2.ppf(0.95, 1) < limit < chi2.ppf(0.99, 1)

    inside = model.cb(0.5, [0], on="Hf", method="lr")
    assert np.isfinite(inside).all()
    of = {"method": "lr", "alpha_ci": 0.01}
    with pytest.warns(UserWarning, match="has no end"):
        lower, upper = model.cb(0.5, [0], on="Hf", **of)
    assert 0 < lower < inside[0] and upper == np.inf
    with pytest.warns(UserWarning, match="has no end"):
        survival = model.cb(0.5, [0], on="sf", **of)
    np.testing.assert_allclose(survival, [0, np.exp(-lower)])
    with pytest.warns(UserWarning, match="incidence are nan"):
        assert np.isnan(model.cb(0.5, [0], "a", **of)).all()
    with pytest.warns(UserWarning, match="rate are nan"):
        assert np.isnan(model.iif_cb(0.5, [0], "a", **of)).all()
    # as short a life as one likes, and the longest where the least hazard
    # allows it
    with pytest.warns(UserWarning, match="no lower bound above 0"):
        soon, late = model.quantile_cb(0.5, [0], **of)
    assert soon == 0
    with pytest.warns(UserWarning, match="has no end"):
        least = model.cb(late, [0], on="ff", **of)[0]
    np.testing.assert_allclose(least, 0.5, rtol=1e-3)


def test_a_scale_stops_at_the_limit_of_hazards_without_bound(monkeypatch):
    """At 99% (99.5% one-sided) the likelihood's limit is inside the region,
    and the lower end of a baseline's scale is 0: the walk to it ends once it
    is level with the limit. It was followed on to scales whose hazards no
    double holds, in 111,000 likelihoods. At 95% the profile crosses before
    the limit, at the same place whether the searches know it or not."""
    rows = _all_late()
    model = CompetingRisksFrailty.fit(**rows)
    name = model.parameter_names[0]
    assert name == "a: alpha"
    crossing = model.param_cb(name, method="lr")
    asked = []
    plain = type(model._lik).neg_ll

    def counted(self, *args):
        asked.append(1)
        return plain(self, *args)

    monkeypatch.setattr(type(model._lik), "neg_ll", counted)
    lower = model.param_cb(name, method="lr", alpha_ci=0.005, bound="lower")
    assert lower == 0
    assert len(asked) < 2000
    monkeypatch.setattr(
        CompetingRisksFrailty, "_limits_of_the_sides", lambda self: {}
    )
    alone = CompetingRisksFrailty.fit(**rows).param_cb(name, method="lr")
    np.testing.assert_allclose(crossing, alone, rtol=1e-9)
    assert (crossing > 0).all()


@pytest.mark.parametrize("twice", [False, True])
def test_an_open_end_is_warned_of_where_the_limit_does_not_show_it(twice):
    """Of exponential baselines the likelihood's limit is inside the 99.8%
    region (one-sided), and a rate has no upper end: shown by the limit,
    where the searches know it. With a covariate given twice, one of its
    coefficients held, they do not, and say that the walk only stopped."""
    rows = _all_late()
    if twice:
        rows["Z"] = np.column_stack([rows["Z"], rows["Z"]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CompetingRisksFrailty.fit(**rows, distribution=Exponential)
    assert bool(model._limits_of_the_sides()) is not twice
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        upper = model.param_cb(
            "a: failure_rate", method="lr", alpha_ci=0.002, bound="upper"
        )
    assert upper == np.inf
    said = [w for w in told if "end short of the edge" in str(w.message)]
    assert len(said) == twice


#: Twelve units of four groups, every one entered late (#2537)
_LATE_TWELVE = {
    "x": [22.7, 16.8, 35.7, 8.6, 10.6, 2.4, 2.8, 3.6, 7.1, 4.0, 2.9, 2.4],
    "Z": [[0], [1], [1], [1], [0], [1], [1], [1], [0], [1], [0], [0]],
    "e": list("aabababaaaba"),
    "groups": np.repeat([1, 2, 3, 4], 3),
    "tl": [9.3, 4.9, 9.6, 4.0, 3.2, 1.2, 0.5, 0.9, 4.4, 1.8, 0.7, 0.5],
    "entry_selects": "groups",
}


def _late_twelve(dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CompetingRisksFrailty.fit(**_LATE_TWELVE, distribution=dist)


def _deviance_held(model, hazard, at):
    """The least deviance, from the parameters ``at``, of the members whose
    cumulative hazard at 10 (and covariate 0) is ``hazard``, for which theta
    is the one left: ``log(1 + theta S) / theta`` at a hazard of ``S``."""
    from scipy.optimize import brentq, minimize

    a, b = model.distributions
    positive = np.array([low == 0 for low, _ in a.bounds] + [False])
    positive = np.r_[positive, positive]

    def natural(u):
        return np.where(positive, np.exp(np.where(positive, u, 0)), u)

    def deviance(u):
        v = natural(u)
        S = a.Hf(10.0, *v[:2]) + b.Hf(10.0, *v[3:5])
        if not hazard < S < 1e300:
            return 1e6

        def short(log_theta):
            grown = np.log1p(np.exp(log_theta) * S)
            return np.log(grown) - log_theta - np.log(hazard)

        theta = np.exp(brentq(short, -30, 50))
        out = 2 * (model._lik.neg_ll(np.r_[v, theta]) - model.neg_ll())
        return out if np.isfinite(out) else 1e6

    u = np.where(positive, np.log(np.where(positive, at, 1)), at)
    with np.errstate(all="ignore"):
        for _ in range(4):
            u = minimize(
                deviance,
                u,
                method="Nelder-Mead",
                options={"fatol": 1e-9, "xatol": 1e-7, "maxfev": 4000},
            ).x
        return deviance(u)


def test_an_end_that_the_familys_own_limit_leaves():
    """Multiples of a LogNormal's hazards are in the region at any size, and
    are no LogNormal's: the cumulative hazard was said to have no upper end,
    at any level. The family's own hazards without bound have a deviance of
    3.935: there is an end at 95%, and none at 99% (#2537)."""
    model = _late_twelve(LogNormal)
    assert model._limit_is_its_own()
    limit = model._limit_deviance()
    np.testing.assert_allclose(limit, 3.9346, atol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = model.cb(10.0, [0], on="Hf", method="lr")
        half = model.cb(10.0, [0], on="Hf", method="lr", alpha_ci=0.5)
        soon, _ = model.quantile_cb(0.5, [0], method="lr")
    crit = chi2.ppf(0.95, 1)
    beside = [0.803, 0.2163, 0.036, 0.907, 0.2506, -0.476]
    held = _deviance_held(model, upper, beside)
    np.testing.assert_allclose(held, crit, atol=1e-3)
    np.testing.assert_allclose([lower, upper], [1.10206, 7.51204], rtol=1e-4)
    assert lower < half[0] < half[1] < upper
    assert 0 < soon < model.qf(0.5, [0])
    with pytest.warns(UserWarning, match="has no end"):
        assert model.cb(10.0, [0], on="Hf", method="lr", alpha_ci=0.01)[1] == (
            np.inf
        )
    # (and a member near the limit: sigma a small share of the fit's)
    far = [0.1974, 0.004, 0.5104, 0.6789, 0.0035, -0.1602]
    np.testing.assert_allclose(
        _deviance_held(model, 14.0, far), limit, atol=2e-3
    )


@pytest.mark.parametrize(
    "dist, limit", [(Gamma, 0.6151), (LogLogistic, -1.1748)]
)
def test_hazards_of_the_family_without_bound_open_the_end(dist, limit):
    """Where the family's own limit is in the region the end is open, and the
    warning says that it is so, not that it is not shown."""
    model = _late_twelve(dist)
    np.testing.assert_allclose(model._limit_deviance(), limit, atol=1e-3)
    with pytest.warns(UserWarning, match="has no end"):
        lower, upper = model.cb(10.0, [0], on="Hf", method="lr")
    assert 0.5 < lower < 5.0 and upper == np.inf


def test_an_end_not_shown_where_the_covariates_multiply_the_hazards():
    """With a covariate that is the same for all of a group the groups' hazards
    can be multiplied, and the limit that is known is a larger family's: where
    it is in the region the bound is open, with a warning that says so."""
    rows = dict(_LATE_TWELVE, Z=np.repeat([[0.0], [0.0], [1.0], [1.0]], 3, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CompetingRisksFrailty.fit(**rows, distribution=LogNormal)
    assert not model._limit_is_its_own() and not model._limits_of_the_sides()
    assert model._limit_deviance() < chi2.ppf(0.95, 1)
    with pytest.warns(UserWarning, match="is not shown to have an end"):
        lower, upper = model.cb(10.0, [0], on="Hf", method="lr")
    assert 0 < lower < np.inf and upper == np.inf


@pytest.mark.parametrize(
    "seed, uppers",
    [
        # (of these two the limit of some of the groups alone is, too)
        (0, [2.770, 3.464]),
        (4, [4.201, 2.729]),
        (1, None),
        (5, None),
    ],
)
def test_an_end_of_a_baseline_that_nothing_scales_is_kept(seed, uppers):
    """The multiples of a LogLogistic's hazards, a larger family, have one in
    the region that is found only from a large theta, and that is none of the
    model's: it opens no end."""
    r = np.random.default_rng(seed)
    g = np.repeat(np.arange(8), 4)
    Z = (g % 2).astype(float)
    u = r.gamma(2, 0.5, 8)[g]
    wear = r.exponential(size=32) / (u * np.exp(0.5 * Z))
    shock = r.exponential(size=32) / (u * np.exp(-0.3 * Z))
    x, y = 10 * wear ** (1 / 1.5), 14 * shock ** (1 / 1.2)
    e = np.where(x < y, "a", "b").astype(object)
    x = np.minimum(x, y)
    late = r.uniform(size=32) < 0.5
    late[::4] = True
    tl = np.where(late, x * r.uniform(0.2, 0.9, 32), 0)
    e[x > 15] = None
    x = np.where(x > 15, np.maximum(15, tl * 1.1), x)
    model = CompetingRisksFrailty.fit(
        x,
        Z[:, None],
        e=e,
        groups=g,
        tl=tl,
        entry_selects="groups",
        distribution=LogLogistic,
    )
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        ends = model.cb([5.0, 5.0], [[0], [1]], on="Hf", method="lr")
    if uppers is None:
        # (where the search stops differs with the platform: 2.08, 1.94
        # or 1.98 for seed 1, 2.79 to 2.87, 2.30 or 2.57 for seed 5)
        assert ((ends[:, 1] > 1.5) & (ends[:, 1] < 4)).all()
    else:
        np.testing.assert_allclose(ends[:, 1], uppers, atol=2e-3)
    assert not [w for w in told if "region at this level" in str(w.message)]


def test_gammas_whose_hazards_grow_without_bound():
    """A Gamma's hazard grows without bound in the shape ``1 - c / t`` past
    an age ``c``, as beta and ``alpha = beta c`` do: with a beta of 2000 in
    both causes such a pair has a deviance of 1.78, so that at 95% the
    cumulative hazard has no upper end. And with an alpha next to 0 in one of
    them it is level, which is likelier: 0.65 at a beta of 190."""
    from scipy.optimize import minimize

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CompetingRisksFrailty.fit(**_LATE_TWELVE, distribution=Gamma)

    def params(u):
        a, b, theta = np.exp(np.clip(u[:3], -300, 300))
        return np.array([a, 2000.0, u[3], b, 2000.0, u[4], theta])

    def deviance(u):
        with np.errstate(all="ignore"):
            nll = model._lik.neg_ll(params(u))
        return 2 * (nll - model.neg_ll()) if np.isfinite(nll) else 1e9

    start = np.r_[np.log(600.0), np.log(600.0), 0.0, 0.0, 0.0]
    for _ in range(3):
        best = minimize(deviance, start, method="Nelder-Mead", tol=1e-6)
        start = best.x
    assert model._limit_deviance() < best.fun < 1.8
    far = model.with_params(params(best.x))
    assert far.Hf(10.0, [0]) > 5.0

    level = [812.25, 567.28, 0.3824, 2.79395e-213, 190.0, 0.01556, 0.4549]
    near = 2 * (model._lik.neg_ll(np.array(level)) - model.neg_ll())
    assert model._limit_deviance() < near < 0.65


def _groups_apart(seed=4, late=(0, 1)):
    """Eight groups of four, a covariate the same for all of a group, and a
    row that entered late in each group whose covariate is in ``late``."""
    r = np.random.default_rng(seed)
    g = np.repeat(np.arange(8), 4)
    Z = (g % 2).astype(float)
    u = r.gamma(2, 0.5, 8)[g]
    wear = r.exponential(size=32) / (u * np.exp(0.5 * Z))
    shock = r.exponential(size=32) / (u * np.exp(-0.3 * Z))
    x, y = 10 * wear ** (1 / 1.5), 14 * shock ** (1 / 1.2)
    e = np.where(x < y, "a", "b").astype(object)
    x = np.minimum(x, y)
    entered = r.uniform(size=32) < 0.5
    entered[::4] = True
    tl = np.where(entered & np.isin(Z, late), x * r.uniform(0.2, 0.9, 32), 0)
    e[x > 15] = None
    x = np.where(x > 15, np.maximum(15, tl * 1.1), x)
    return {
        "x": x,
        "Z": Z[:, None],
        "e": e,
        "groups": g,
        "tl": tl,
        "entry_selects": "groups",
        "distribution": Exponential,
    }


def test_the_hazards_of_some_groups_alone_can_have_no_end():
    """With a covariate that is the same for all of a group the hazards at 0
    of it can grow without bound and those at 1 stay, the coefficients
    falling as the rates grow: the cumulative hazard at 0 has no upper end,
    and was given one of 5,849 without a word. At 1 it has one."""
    from scipy.optimize import minimize

    model = CompetingRisksFrailty.fit(**_groups_apart())
    assert model._limit_deviance() > chi2.ppf(0.95, 1)
    with pytest.warns(UserWarning, match="size in those groups") as said:
        (low, up), (low_1, up_1) = model.cb(
            [5.0, 5.0], [[0], [1]], on="Hf", method="lr"
        )
    assert len(said) == 1
    assert 0 < low < 2 and up == np.inf
    assert 0 < low_1 < model.Hf(5.0, [1]) < up_1 < 10

    # A member with a hazard so large, inside the region
    def params(u):
        a, b, theta = np.exp(np.clip(u[:3], -300, 300))
        return np.array(
            [1e5, np.log(a / 1e5), 1e5 * b, np.log(a / 1e5) + u[3], theta]
        )

    def deviance(u):
        return 2 * (model._lik.neg_ll(params(u)) - model.neg_ll())

    start = np.array([np.log(0.1), 0.0, 0.0, 0.0])
    for _ in range(3):
        best = minimize(deviance, start, method="Nelder-Mead", tol=1e-8)
        start = best.x
    ways, _ = model._ways()
    (limit,) = [
        model._limit_on(j)
        for j, way in enumerate(ways)
        if (way.at(np.zeros((1, 1))) > 0).any()
    ]
    np.testing.assert_allclose(best.fun, limit, atol=1e-3)
    assert limit < chi2.ppf(0.95, 1)
    # (the population's grows as the log of the hazard)
    assert model.with_params(params(best.x)).Hf(5.0, [0]) > 50

    # The same region, of a quantile and of a rate
    with pytest.warns(UserWarning, match="no lower bound above 0"):
        soon = model.quantile_cb([0.5, 0.5], [[1], [0]], method="lr")
    assert soon[0, 0] > 0 and soon[1, 0] == 0 and (soon[:, 1] > 1).all()
    with pytest.warns(UserWarning, match="rate has no lower bound above 0"):
        rate = model.iif_cb(
            [5.0, 5.0], [[1], [0]], "a", method="lr", bound="lower"
        )
    assert 0 < rate[0] < model.iif(5.0, [1], "a") and rate[1] == 0


def _twelve_units():
    """#2541's: of its groups those at 0 alone have hazards without end."""
    return CompetingRisksFrailty.fit(
        [1.6, 6.0, 2.2, 15.0, 20.3, 7.7, 2.1, 15.0, 10.0, 7.0, 15.0, 14.4],
        np.repeat([0, 1, 0, 1], 3)[:, None],
        e=["b", "a", "b", None, None, "a", "a", None, "a", "a", None, "b"],
        groups=np.repeat([1, 2, 3, 4], 3),
        tl=[0.7, 1.9, 1.9, 6.7, 18.5, 5.8, 1.8, 12.0, 0.0, 3.6, 0.0, 0.0],
        entry_selects="groups",
        distribution=Exponential,
    )


def test_twelve_units_of_which_two_groups_have_no_end():
    """The limit of the groups at 0 alone is 0.6627, by a likelihood
    written for it, and that of all of them 4.739. The upper bound was
    4,695, without a word."""
    model = _twelve_units()
    np.testing.assert_allclose(model._limit_deviance(), 4.739, atol=1e-3)
    least = min(model._limit_on(j) for j in range(len(model._ways()[0])))
    np.testing.assert_allclose(least, 0.6627, atol=1e-4)
    with pytest.warns(UserWarning, match="every group of some covariates"):
        lower, upper = model.cb(5.0, [0], on="Hf", method="lr")
    assert 0.4 < lower < 0.6 and upper == np.inf


def test_an_incidence_beside_hazards_of_some_groups_without_end():
    """It is a share of the failures however large the hazards are: its
    bounds at 80% are the extremes over the region (by a search written for
    it: 0.24006 and 0.81291), with the limit in it, where the share of cause
    a goes from 0.205 less than 1 down to 0.381. They were nan."""
    from scipy.optimize import minimize

    model = _twelve_units()
    crit = chi2.ppf(0.8, 1)
    with pytest.warns(UserWarning, match="on the incidence take that in"):
        ends = model.cb(5.0, [0], "a", method="lr", alpha_ci=0.2)
    np.testing.assert_allclose(ends, [0.24006, 0.81291], atol=2e-4)
    zero = np.zeros(1)
    low, high = model._share_ends(zero, 0, crit)
    assert ends[0] < low < high < ends[1]
    other = model._share_ends(zero, 1, crit)
    np.testing.assert_allclose(other, [1 - high, 1 - low], atol=1e-5)

    # At either share the likeliest member with hazards so large at 0 has
    # the level's deviance
    for share in (low, high):

        def params(u):
            rate, theta = np.exp(u[:2])
            return np.array(
                [
                    1e6 * share,
                    np.log(rate / 1e6),
                    1e6 * (1 - share),
                    np.log(rate / 1e6) + u[2],
                    theta,
                ]
            )

        def deviance(u):
            return 2 * (model._lik.neg_ll(params(u)) - model.neg_ll())

        start = np.array([np.log(0.1), 0.0, 0.0])
        for _ in range(3):
            best = minimize(deviance, start, method="Nelder-Mead", tol=1e-8)
            start = best.x
        np.testing.assert_allclose(best.fun, crit, atol=2e-3)


def test_the_share_of_the_cause_that_comes_first():
    """Of Weibulls whose hazards grow alike the one with the smaller shape
    has every failure in the end, and which that is the data can leave
    open."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = {**_groups_apart(), "distribution": Weibull}
        model = CompetingRisksFrailty.fit(**rows)
    zero = np.zeros(1)
    for crit, expected in ((0.0, None), (50.0, (0.0, 1.0))):
        assert model._share_ends(zero, 0, crit) == expected
    at = min(model._limit_on(j) for j in range(2))
    a, b = (model._share_ends(zero, k, at + 1e-6) for k in range(2))
    assert sorted([a, b]) == [(0.0, 0.0), (1.0, 1.0)]


@pytest.mark.parametrize("late", [(0, 1), (1,), ()])
def test_the_ways_for_the_hazards_of_some_groups_to_grow(late):
    """Of the groups at 0, of those at 1, and only of ones entered late."""
    from surpyval.univariate.competing_risks.regression._growing_groups import (  # noqa: E501
        ways_to_grow,
    )

    rows = _groups_apart(late=late)
    ways, every = ways_to_grow(CompetingRisksFrailty.fit(**rows)._lik)
    assert every
    grown = {
        tuple(bool(rate > 0) for rate in way.at(np.array([[0.0], [1.0]]))[0])
        for way in ways
    }
    assert grown == {(z == 0, z == 1) for z in late}

    # None where the covariate varies within the groups, nor with no
    # selection of groups
    rows["Z"] = np.random.default_rng(1).normal(size=(32, 1))
    assert ways_to_grow(CompetingRisksFrailty.fit(**rows)._lik) == ([], True)
    rows = {**_groups_apart(late=late), "entry_selects": "units"}
    assert ways_to_grow(CompetingRisksFrailty.fit(**rows)._lik) == ([], True)


def _two_covariates(seed):
    """Twelve groups of three, all entered late, and two covariates that are
    the same for all of a group: three groups of each pattern."""
    r = np.random.default_rng([77, seed])
    g = np.repeat(np.arange(12), 3)
    patterns = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 3)
    Z = r.permutation(patterns)[g].astype(float)
    u = r.gamma(2, 0.5, 12)[g]
    x = 10 * r.exponential(size=36) / (u * np.exp(Z @ [0.5, -0.4]))
    y = 14 * r.exponential(size=36) / (u * np.exp(Z @ [-0.3, 0.5]))
    e = np.where(x < y, "a", "b").astype(object)
    x = np.minimum(x, y)
    late = r.uniform(size=36) < 0.5
    late[::3] = True
    tl = np.where(late, x * r.uniform(0.2, 0.9, 36), 0)
    e[x > 25] = None
    x = np.where(x > 25, np.maximum(25, tl * 1.1), x)
    return CompetingRisksFrailty.fit(
        x,
        Z,
        e=e,
        groups=g,
        tl=tl,
        entry_selects="groups",
        distribution=Exponential,
    )


@pytest.mark.parametrize(
    "seed, limits",
    [
        (0, {"00 01": 7.883, "10 11": 2.672, "00 10": 8.916, "01 11": 0.0}),
        # (of the last the least is on the way of the first as well)
        (13, {"00 01": 1.477, "10 11": 0.729, "00 10": 0.17, "01 11": 1.848}),
    ],
)
def test_every_set_of_groups_that_can_grow_by_itself(seed, limits):
    """Each value of each of two covariates is such a set; the limits by
    a likelihood written for them, each group's hazards raised by hand."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _two_covariates(seed)
    patterns = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    ways, every = model._ways()
    alone = [model._limit_on(j) for j in range(4)]
    found = {}
    for j, way in enumerate(ways):
        grow = patterns[(way.at(patterns) > 0).any(axis=0)]
        beside = [
            model._limit_on(k, j) for k in range(4) if alone[k] < alone[j]
        ]
        found[" ".join(f"{a}{b}" for a, b in grow)] = min([alone[j], *beside])
    assert every and found.keys() == limits.keys()
    for some, limit in limits.items():
        np.testing.assert_allclose(found[some], limit, atol=1e-3)
    if seed == 0:
        with pytest.warns(UserWarning, match="size in those groups"):
            upper = model.cb([5.0] * 4, patterns, on="Hf", method="lr")[:, 1]
        assert np.isinf(upper).tolist() == [False, True, True, True]


def test_a_covariate_of_many_values_that_is_the_same_for_a_group():
    """Of its two ways one grows from its least value on and the other from
    its greatest down: ten to two hundred times as fast in one group as in
    another."""
    r = np.random.default_rng([88, 3, 1, 1, 12])
    g = np.repeat(np.arange(12), 3)
    Z = r.normal(size=(12, 1)).round(2)[g]
    slopes = 0.4 * r.normal(size=(2, 1))
    u = r.gamma(2, 0.5, 12)[g]
    x = 10 * r.exponential(size=36) / (u * np.exp(Z @ slopes[0]))
    y = 12 * r.exponential(size=36) / (u * np.exp(Z @ slopes[1]))
    e = np.where(x < y, "a", "b").astype(object)
    x = np.minimum(x, y)
    late = r.uniform(size=36) < 0.5
    late[::3] = True
    tl = np.where(late, x * r.uniform(0.2, 0.9, 36), 0)
    e[x > 25] = None
    x = np.where(x > 25, np.maximum(25, tl * 1.1), x)
    model = CompetingRisksFrailty.fit(
        x,
        Z,
        e=e,
        groups=g,
        tl=tl,
        entry_selects="groups",
        distribution=Exponential,
    )
    ways, every = model._ways()
    assert every and len(ways) == 2
    at_ends = np.array([[Z.min()], [Z.max()]])
    for way in ways:
        rates = way.at(at_ends)[0]
        assert sorted(rates) == pytest.approx([0.0, 1.0], abs=1e-12)
    # (by a likelihood written for them)
    limits = sorted(model._limit_on(j) for j in range(2))
    np.testing.assert_allclose(limits, [2.798, 4.342], atol=1e-3)
    with pytest.warns(UserWarning, match="has no end"):
        upper = model.cb(5.0, [Z.min()], on="Hf", method="lr")[1]
    assert upper == np.inf


def test_extreme_rays_against_every_choice_of_equalities():
    from surpyval.univariate.competing_risks.regression._growing_groups import (  # noqa: E501
        extreme_rays,
    )

    rng = np.random.default_rng(20261229)
    for q, m in ((2, 9), (3, 12), (4, 14), (5, 12)):
        for whole in (False, True):
            # (whole numbers: many equalities at one ray)
            M = rng.normal(size=(m, q))
            if whole:
                M = rng.integers(0, 2, (m, q)).astype(float)
            M[:, 0] = 1.0
            M = np.vstack([M, np.eye(q)[:1], np.eye(q)])
            rays, every = extreme_rays(M)
            by_choice = set()
            for some in itertools.combinations(range(len(M)), q - 1):
                _, sizes, V = np.linalg.svd(M[list(some)])
                if sizes[-1] > 1e-9:
                    for y in (V[-1], -V[-1]):
                        if (M @ y > -1e-9).all():
                            by_choice.add(tuple(np.round(y, 6) + 0.0))
            assert every
            assert {tuple(np.round(y, 6) + 0.0) for y in rays} == by_choice


@pytest.mark.parametrize("cap", ["rays", "limits"])
def test_more_ways_than_are_looked_at_are_warned_of(monkeypatch, cap):
    """The end is the one that the search finds, as without a look at some
    of the groups alone."""
    from surpyval.univariate.competing_risks.regression import (
        _growing_groups,
        shared_frailty,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, again = _two_covariates(2), _two_covariates(2)
    asked = ([5.0, 5.0], [[0, 0], [1, 1]])
    closed = model.cb(*asked, on="Hf", method="lr")
    assert np.isfinite(closed).all()
    if cap == "rays":
        monkeypatch.setattr(_growing_groups, "_MOST", 2)
    else:
        monkeypatch.setattr(shared_frailty, "_MOST_LIMITS", 1)
    with pytest.warns(UserWarning, match="more ways than were looked at"):
        found = again.cb(*asked, on="Hf", method="lr")
    np.testing.assert_array_equal(found, closed)


def test_the_region_ends_where_a_group_has_no_late_entry(data):
    rows = _all_late()
    units = CompetingRisksFrailty.fit(**rows, entry_selects="units")
    assert units._limit_deviance() == np.inf
    rows["tl"] = np.where(rows["groups"] == 0, 0.0, rows["tl"])
    assert CompetingRisksFrailty.fit(**rows)._limit_deviance() == np.inf
    assert CompetingRisksFrailty.fit(**data)._limit_deviance() == np.inf
