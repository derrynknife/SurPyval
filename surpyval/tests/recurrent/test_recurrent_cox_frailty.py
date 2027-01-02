"""``RecurrentCoxFrailty``: the Andersen-Gill model with a frailty.

Its likelihood is checked against one written out here (the marginal
likelihood with the baseline's jumps as parameters, maximised by a
general optimiser), against ``CoxFrailty`` where the data have no delayed
entry, against ``AndersenGill`` without frailty, and against
``ProportionalIntensityNHPP(frailty="gamma")`` on power-law data; its
estimates against the truth of simulated histories, late entry among
them. The seeds, sizes and tolerances of the simulations were fixed
before they were run.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2

import surpyval as sp
from surpyval.recurrent import (
    AndersenGill,
    ProportionalIntensityNHPP,
    RecurrentCoxFrailty,
)
from surpyval.recurrent.regression import RecurrentCoxFrailtyModel
from surpyval.recurrent.regression._cox_frailty_engine import frailty_terms
from surpyval.recurrent.regression._cox_frailty_proof import (
    check_recurrent_cox_frailty,
)
from surpyval.recurrent.shared_frailty import mixed_poisson_log_moment
from surpyval.utils.linalg import scale_free_hessian
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

FAMILIES = ("gamma", "lognormal")


def simulate(
    rng,
    items,
    theta,
    beta=(0.7, -0.4),
    end=10.0,
    late=0.0,
    family="gamma",
    cluster_size=1,
    scale=0.12,
    shape=1.4,
):
    """Event logs of a process of cumulative intensity ``u scale t^shape
    exp(beta'Z)``, each item watched from a uniform entry in ``(0, late)``
    to a uniform end in ``(end / 2, end)`` after it."""
    clusters = items // cluster_size
    if theta == 0:
        u = np.ones(clusters)
    elif family == "gamma":
        u = rng.gamma(1 / theta, theta, clusters)
    else:
        u = np.exp(rng.normal(0, np.sqrt(theta), clusters))
    out = {k: [] for k in ("x", "Z", "i", "c", "tl", "cluster")}
    for k in range(items):
        z = np.array([float(k % 2), rng.normal()])
        rate = u[k // cluster_size] * scale * np.exp(z @ np.array(beta))
        entry = rng.uniform(0, late) if late else 0.0
        stop = entry + rng.uniform(end / 2, end)
        low, high = rate * entry**shape, rate * stop**shape
        events = np.sort(rng.uniform(low, high, rng.poisson(high - low)))
        times = np.r_[(events / rate) ** (1 / shape), stop]
        size = times.size
        out["x"].append(times)
        out["Z"].append(np.tile(z, (size, 1)))
        out["i"].append(np.full(size, k))
        out["c"].append(np.r_[np.zeros(size - 1, int), 1])
        out["tl"].append(np.full(size, entry))
        out["cluster"].append(np.full(size, k // cluster_size))
    return {k: np.concatenate(v) for k, v in out.items()}


#: Seven items with late entries, a gap, a covariate that changes within
#: an item, and event times tied between items (4 and 6). The last item
#: has far more events than the others, so that theta's maximum is inside
#: its range.
SMALL = {
    "i": [1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, *[7] * 7],
    "xl": [
        0,
        1,
        3,
        4,
        6,
        0,
        4,
        8,
        2,
        6,
        1,
        4,
        5,
        0,
        2,
        7,
        3,
        0,
        1,
        1.5,
        2,
        4,
        5,
        6,
    ],
    "xr": [
        1,
        3,
        4,
        6,
        9,
        4,
        7,
        10,
        6,
        9,
        4,
        5,
        9,
        2,
        6,
        10,
        10,
        1,
        1.5,
        2,
        4,
        5,
        6,
        10,
    ],
    "c": [
        0,
        0,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
    ],
    "Z": [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, *[1] * 7],
}


def neg_ll_by_hand(v, d, family, cluster=None):
    """The negative marginal log-likelihood at ``v = (log h, beta, log
    theta)``, one row and one cluster at a time."""
    rows = list(zip(*(d[k] for k in ("i", "xl", "xr", "c", "Z"))))
    times = sorted({r[2] for r in rows if r[3] == 0})
    h, beta, theta = np.exp(v[: len(times)]), v[-2], float(np.exp(v[-1]))
    of = cluster or {r[0]: r[0] for r in rows}
    out = 0.0
    for g in sorted(set(of.values())):
        D, A = 0, 0.0
        for i, xl, xr, c, z in rows:
            if of[i] != g:
                continue
            at_risk = [k for k, t in enumerate(times) if xl < t <= xr]
            A += np.exp(beta * z) * sum(h[k] for k in at_risk)
            if c == 0:
                D += 1
                out += np.log(h[times.index(xr)]) + beta * z
        if family == "gamma":
            nu = 1 / theta
            out += gammaln(D + nu) - gammaln(nu) + nu * np.log(nu)
            out -= (D + nu) * np.log(A + nu)
        else:

            def f(w):
                return np.exp(D * w - A * np.exp(w) - w**2 / (2 * theta))

            size = 12 * np.sqrt(theta)
            value = quad(f, -size, size, epsabs=0, epsrel=1e-11, limit=200)[0]
            out += np.log(value) - 0.5 * np.log(2 * np.pi * theta)
    return -out


# ---------------------------------------------------------------------------
# The likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("theta", [1e-6, 0.03, 0.7, 6.0])
@pytest.mark.parametrize("family", FAMILIES)
def test_the_cluster_terms_and_their_derivatives(family, theta):
    D = np.array([0.0, 0.0, 1.0, 4.0, 40.0])
    A = np.array([0.02, 25.0, 1.5, 9.0, 21.0])
    psi, pa, paa, pt, pat, ptt = frailty_terms(D, A, theta, family)
    np.testing.assert_allclose(
        psi, mixed_poisson_log_moment(D, A, theta, family), rtol=1e-12
    )

    def moment(k):
        above = mixed_poisson_log_moment(D + k, A, theta, family)
        return np.exp(above - psi)

    np.testing.assert_allclose(-pa, moment(1), rtol=1e-10)
    np.testing.assert_allclose(paa, moment(2) - moment(1) ** 2, rtol=1e-6)
    if theta < 1e-3:
        return  # (the differences below are rounding)
    e = 1e-4 * theta
    up, down = (frailty_terms(D, A, theta + s * e, family) for s in (1, -1))
    for k, derivative in ((0, pt), (1, pat), (3, ptt)):
        by_difference = (up[k] - down[k]) / (2 * e)
        np.testing.assert_allclose(
            derivative, by_difference, rtol=1e-5, atol=1e-7
        )


def by_hand(family, cluster=None):
    """The maximum of :func:`neg_ll_by_hand` on ``SMALL``, and the
    covariance of ``(beta, theta)`` from its numerical Hessian."""
    n_times = len({t for t, c in zip(SMALL["xr"], SMALL["c"]) if c == 0})

    def f(v):
        return neg_ll_by_hand(v, SMALL, family, cluster)

    v = np.r_[np.full(n_times, -1.0), 0.1, -0.5]
    v = minimize(f, v, method="BFGS").x
    # (by Newton's steps from there, on central differences)
    step = 1e-4 * np.eye(v.size)
    for _ in range(4):
        grad = [(f(v + e) - f(v - e)) / 2e-4 for e in step]
        v = v - np.linalg.solve(scale_free_hessian(f, v), grad)
    natural = np.r_[v[:-1], np.exp(v[-1])]
    H = scale_free_hessian(lambda p: f(np.r_[p[:-1], np.log(p[-1])]), natural)
    return v, -f(v), np.linalg.inv(H)


@pytest.mark.parametrize(
    "family,cluster",
    [
        ("gamma", None),
        ("lognormal", None),
        ("gamma", {1: "a", 2: "b", 3: "c", 4: "d", 5: "d", 6: "b", 7: "a"}),
    ],
)
def test_the_fit_is_the_maximum_of_the_marginal_likelihood(family, cluster):
    v, ll, cov = by_hand(family, cluster)
    model = RecurrentCoxFrailty.fit_tvc(
        **SMALL, family=family, tie_method="breslow", cluster=cluster
    )
    assert model.maximum == "not proven" and model.theta > 0
    np.testing.assert_allclose(np.log(model.h0), v[:-2], atol=2e-5)
    np.testing.assert_allclose(model.params, [v[-2], np.exp(v[-1])], atol=2e-5)
    np.testing.assert_allclose(model.covariance(), cov[-2:, -2:], rtol=2e-3)
    # The two likelihoods differ by the constant that makes the model's
    # the partial likelihood at theta = 0
    deaths = np.unique(
        [t for t, c in zip(SMALL["xr"], SMALL["c"]) if c == 0],
        return_counts=True,
    )[1]
    constant = np.sum(deaths * np.log(deaths) - deaths)
    assert model.log_likelihood == pytest.approx(ll - constant, abs=1e-8)
    # The delta method's variance of the log mean count
    n = deaths.size
    for t, z in ((4, 1), (10, 0)):
        reached = np.unique(
            [x for x, c in zip(SMALL["xr"], SMALL["c"]) if c == 0]
        )
        h = np.where(reached <= t, model.h0, 0.0)
        grad = np.r_[h / h.sum(), z, 0.5 if family == "lognormal" else 0]
        se = np.sqrt(grad @ cov @ grad)
        value = model.cif(t, [z])
        np.testing.assert_allclose(
            model.cif_cb(t, [z], alpha_ci=0.1),
            value * np.exp(np.array([-1, 1]) * 1.6448536 * se),
            rtol=1e-3,
        )
    assert n == model.x.size


@pytest.mark.parametrize("tie_method", ["efron", "breslow"])
def test_without_delayed_entry_it_is_cox_frailty(tie_method):
    """Rows of clusters, each at risk from 0 and with a tie or two: the
    data ``CoxFrailty`` takes, and its fit (checked against R's)."""
    df = sp.datasets.load_kidney()
    x = np.ceil(np.asarray(df["time"], dtype=float) / 10)
    Z = np.column_stack([df["age"], df["sex"] == 2])
    c, groups = np.asarray(1 - df["status"]), np.asarray(df["id"])
    cox = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=groups, tie_method=tie_method)
    model = RecurrentCoxFrailty.fit_tvc(
        np.arange(x.size),
        np.zeros(x.size),
        x,
        c,
        Z,
        cluster=groups,
        tie_method=tie_method,
    )
    assert np.unique(x[c == 0]).size < (c == 0).sum()
    np.testing.assert_allclose(model.params, cox.params, atol=1e-6)
    assert model.log_likelihood == pytest.approx(cox.log_likelihood, abs=1e-9)
    assert model.log_likelihood_no_frailty == pytest.approx(
        cox.log_likelihood_no_frailty, abs=1e-9
    )
    u = [cox.frailties[str(k)] for k in model.cluster_ids]
    np.testing.assert_allclose(model.frailties()["frailty"], u, atol=1e-6)
    np.testing.assert_allclose(
        model.H0, cox.H0[np.searchsorted(cox.x, model.x)], rtol=1e-6
    )
    # theta's profile, so its likelihood-ratio interval, is the same
    np.testing.assert_allclose(
        model.param_cb("theta", method="lr"),
        cox.param_cb("theta", method="lr"),
        rtol=1e-5,
    )


@pytest.mark.parametrize("theta", [0.0, 1e-9])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("tie_method", ["efron", "breslow"])
def test_no_frailty_is_andersen_gill(tie_method, family, theta):
    rows = {k: np.asarray(v) for k, v in SMALL.items()}
    ag = AndersenGill.fit_tvc(**rows, tie_method=tie_method)
    model = RecurrentCoxFrailty.fit_tvc(
        **rows, tie_method=tie_method, family=family, theta=theta
    )
    np.testing.assert_allclose(model.beta, ag.params, atol=1e-7)
    assert model.log_likelihood == pytest.approx(ag.log_likelihood, abs=1e-7)
    np.testing.assert_allclose(
        model.cif([2, 5, 9], [1]), ag.cif([2, 5, 9], [1]), rtol=1e-7
    )
    if theta == 0:
        np.testing.assert_allclose(
            model.covariance()[:1, :1], ag.naive_covariance(), rtol=1e-6
        )
        assert model.aic() == pytest.approx(ag.aic())


def test_data_that_differ_too_little_give_theta_zero():
    counts = np.array([3, 3, 3, 3, 3, 3])
    x = np.concatenate(
        [
            np.r_[60 * (np.arange(n) + 0.5) / n + k, 66]
            for k, n in enumerate(counts)
        ]
    )
    i = np.repeat(np.arange(6), counts + 1)
    c = (x == 66).astype(int)
    with pytest.warns(UserWarning, match="estimated at its boundary 0"):
        model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
    ag = AndersenGill.fit(x, i % 2, i=i, c=c)
    np.testing.assert_allclose(model.beta, ag.params, atol=1e-8)
    assert model.theta == 0 and model.maximum == "not proven"
    test = model.frailty_test()
    assert test["statistic"].iloc[0] == 0 and test["p"].iloc[0] == 1
    assert np.isnan(model.param_cb("theta")).all()
    assert (model.frailties()["frailty"] == 1).all()
    lower, upper = model.param_cb("theta", method="lr")
    assert lower == 0 and 0 < upper < 2


# ---------------------------------------------------------------------------
# Simulated histories
# ---------------------------------------------------------------------------
def test_it_agrees_with_the_parametric_model_on_power_law_data():
    """The same model with a power-law baseline, on power-law data: the
    two differ by the baseline's estimate, well within a standard error."""
    d = simulate(np.random.default_rng(20261224), 150, 0.5)
    keys = ("x", "Z", "i", "c")
    model = RecurrentCoxFrailty.fit(**{k: d[k] for k in keys})
    nhpp = ProportionalIntensityNHPP.fit(
        **{k: d[k] for k in keys}, frailty="gamma"
    )
    se = model.standard_errors()
    assert np.all(np.abs(model.beta - nhpp.coeffs) < 0.5 * se[:2])
    assert abs(model.theta - nhpp.theta) < 0.5 * se[2]
    t = np.array([2.0, 5.0, 8.0])
    lower, upper = model.cif_cb(t, [1.0, 0.0]).T
    curve = nhpp.cif(t, Z=[1.0, 0.0])
    assert np.all((lower < curve) & (curve < upper))
    np.testing.assert_allclose(
        model.frailties()["frailty"], nhpp.frailties()["frailty"], rtol=0.15
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_the_truth_is_recovered_with_late_entry(family):
    """30 samples of 150 items entering uniformly over (0, 8): the
    average estimate is within 3 of its Monte Carlo standard errors of
    the truth (``theta``'s, whose maximum likelihood estimate has a bias
    of order 1 / items, within 0.03 more)."""
    rng = np.random.default_rng(20261225)
    theta, t = 0.6, 9.0
    truth = np.array([0.7, -0.4, theta, 0.12 * t**1.4])
    fits = []
    for _ in range(30):
        d = simulate(rng, 150, theta, late=8.0, family=family)
        d.pop("cluster")
        model = RecurrentCoxFrailty.fit(**d, family=family)
        fits.append(np.r_[model.params, model.cif(t, [0.0, 0.0], frailty=1.0)])
    fits = np.array(fits)
    error = np.abs(fits.mean(axis=0) - truth)
    allowed = 3 * fits.std(axis=0, ddof=1) / np.sqrt(len(fits))
    allowed[2] += 0.03
    assert np.all(error < allowed), (error, allowed)


def test_late_entry_takes_no_correction_for_survival():
    """At the true intensity, the likelihood of ``theta`` from many items
    that enter late: ``E[u^D e^{-u(H(stop) - H(entry))}]`` finds the
    truth, and the correction a single-event time needs (dividing by
    ``E[e^{-u H(entry)}]``, an item kept only if it had no event before)
    does not."""
    rng = np.random.default_rng(20261226)
    theta, size = 0.6, 20000
    u = rng.gamma(1 / theta, theta, size)
    entry = rng.uniform(1.0, 8.0, size)
    H_entry, H_stop = 0.12 * entry**1.4, 0.12 * (entry + 5) ** 1.4
    D = rng.poisson(u * (H_stop - H_entry)).astype(float)

    def best(ll):
        return minimize_scalar(
            lambda v: -ll(v), bounds=(0.05, 3.0), method="bounded"
        ).x

    def watched(v):
        return frailty_terms(D, H_stop - H_entry, v, "gamma")[0].sum()

    def survived(v):
        zero = np.zeros(size)
        after = frailty_terms(D, H_stop, v, "gamma")[0]
        return (after - frailty_terms(zero, H_entry, v, "gamma")[0]).sum()

    assert abs(best(watched) - theta) < 0.03
    assert abs(best(survived) - theta) > 0.1


def test_a_frailty_shared_by_a_cluster_of_items():
    d = simulate(
        np.random.default_rng(20261227), 240, 0.5, cluster_size=3, late=3.0
    )
    keep = {k: d[k] for k in ("x", "Z", "i", "c", "tl")}
    model = RecurrentCoxFrailty.fit(**keep, cluster=d["cluster"])
    assert model.n_clusters == 80 and model.n_items == 240
    error = np.abs(model.params - [0.7, -0.4, 0.5])
    assert np.all(error < 3 * model.standard_errors())
    mapping = dict(zip(d["i"].tolist(), d["cluster"].tolist()))
    again = RecurrentCoxFrailty.fit(**keep, cluster=mapping)
    np.testing.assert_array_equal(model.params, again.params)


def test_the_size_of_the_frailty_test():
    """200 samples of 60 items without frailty: the 5% test rejects a
    count within 3 binomial standard deviations of 10."""
    rng = np.random.default_rng(20261228)
    rejected = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(200):
            d = simulate(rng, 60, 0.0)
            model = RecurrentCoxFrailty.fit(d["x"], d["Z"], d["i"], d["c"])
            rejected += model.frailty_test()["p"].iloc[0] < 0.05
    assert abs(rejected - 10) <= 3 * np.sqrt(200 * 0.05 * 0.95)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data():
    d = simulate(np.random.default_rng(3), 30, 0.7)
    return {k: d[k] for k in ("x", "Z", "i", "c")}


@pytest.fixture(scope="module", params=FAMILIES)
def model(request, data):
    return RecurrentCoxFrailty.fit(**data, family=request.param)


def test_the_means_and_the_frailties(model):
    t = np.array([1.0, 4.0, 9.0])
    z = [1.0, 0.3]
    one = model.cif(t, z, frailty=1.0)
    mean = np.exp(model.theta / 2) if model.family == "lognormal" else 1.0
    np.testing.assert_allclose(model.cif(t, z), mean * one)
    np.testing.assert_allclose(model.cif(t, z, frailty=2.5), 2.5 * one)
    table = model.frailties()
    # At the maximum the expected counts at the predicted frailties add up
    # to the events
    total = (table["expected"] * table["frailty"]).sum()
    assert total == pytest.approx(model.n_events)
    assert (table.iloc[:, 3] < table["frailty"]).all()
    assert (table.iloc[:, 4] > table["frailty"]).all()
    if model.family == "gamma":
        nu = 1 / model.theta
        np.testing.assert_allclose(
            table["frailty"],
            (table["events"] + nu) / (table["expected"] + nu),
        )
    stat = 2 * (model.log_likelihood - model.log_likelihood_no_frailty)
    test = model.frailty_test()
    assert test["p"].iloc[0] == pytest.approx(chi2.sf(stat, 1) / 2)


def test_the_likelihood_ratio_bound_is_the_fits_own(model, data):
    """At each end of ``theta``'s interval, the refit with ``theta`` held
    there is 1.92 below the maximum."""
    for end in model.param_cb("theta", method="lr"):
        held = RecurrentCoxFrailty.fit(
            **data, family=model.family, theta=float(end)
        )
        drop = model.log_likelihood - held.log_likelihood
        assert 2 * drop == pytest.approx(chi2.isf(0.05, 1), abs=1e-4)
        assert held.theta == end
    lower, upper = model.param_cb("coef_0", method="lr")
    assert lower < model.beta[0] < upper


def test_the_bootstrap(model):
    lower, upper = model.param_cb(
        "theta", method="bootstrap", n_boot=40, random_state=1
    )
    assert 0 <= lower < upper
    cb = model.cif_cb(
        [0.0, 3.0, 8.0], [0, 0], method="bootstrap", n_boot=40, random_state=1
    )
    assert cb.shape == (3, 2) and np.all(cb[0] == 0)
    assert np.all(cb[1:, 0] < cb[1:, 1])
    again = model.cif_cb(
        [0.0, 3.0, 8.0], [0, 0], method="bootstrap", n_boot=40, random_state=1
    )
    np.testing.assert_array_equal(cb, again)


def test_saving_and_pickling(model):
    saved = json.loads(json.dumps(model.to_dict()))
    restored = RecurrentCoxFrailtyModel.from_dict(saved)
    unpickled = pickle.loads(pickle.dumps(model))
    for other in (restored, unpickled):
        np.testing.assert_array_equal(other.params, model.params)
        np.testing.assert_array_equal(
            other.cif([2, 7], [1, 0]), model.cif([2, 7], [1, 0])
        )
        np.testing.assert_array_equal(
            other.param_cb("theta"), model.param_cb("theta")
        )
        pd.testing.assert_frame_equal(other.frailties(), model.frailties())
        pd.testing.assert_frame_equal(
            other.frailty_test(), model.frailty_test()
        )
        assert repr(other) == repr(model)
    np.testing.assert_array_equal(
        unpickled.cif_cb(5, [1, 0]), model.cif_cb(5, [1, 0])
    )
    with pytest.raises(ValueError, match="does not keep"):
        restored.cif_cb(5, [1, 0])
    with pytest.raises(ValueError, match="does not keep"):
        restored.param_cb("theta", method="lr")


def test_the_ways_of_fitting(data):
    model = RecurrentCoxFrailty.fit(**data, tl=np.zeros(data["x"].size))
    same = RecurrentCoxFrailty.fit(**data)
    np.testing.assert_array_equal(model.params, same.params)
    frame = pd.DataFrame(data["Z"], columns=["a", "b"])
    frame["t"], frame["unit"], frame["c"] = data["x"], data["i"], data["c"]
    frame["entry"], frame["site"] = 0.0, frame["unit"] // 2
    frame["start"] = np.where(
        frame["unit"].diff() == 0, frame["t"].shift(), 0.0
    )
    named = RecurrentCoxFrailty.fit_from_df(
        frame, "t", ["a", "b"], "unit", "c", tl_col="entry"
    )
    np.testing.assert_array_equal(named.params, same.params)
    assert named.parameter_names == ["a", "b", "theta"]
    np.testing.assert_array_equal(
        named.cif([3, 4], frame[["b", "a"]].iloc[:2]),
        same.cif([3, 4], data["Z"][:2]),
    )
    rows = RecurrentCoxFrailty.fit_tvc_from_df(
        frame, "unit", "start", "t", "c", ["a", "b"], cluster_col="site"
    )
    by_site = RecurrentCoxFrailty.fit(
        **data, cluster={k: k // 2 for k in range(30)}
    )
    np.testing.assert_allclose(rows.params, by_site.params, rtol=1e-9)
    centred = RecurrentCoxFrailty.fit(**data, center=True)
    np.testing.assert_allclose(centred.params, same.params, rtol=1e-9)
    np.testing.assert_allclose(
        centred.cif([3, 9], [1, 2]), same.cif([3, 9], [1, 2]), rtol=1e-9
    )


def test_a_surpyval_data_with_late_entry():
    d = simulate(np.random.default_rng(8), 25, 0.6, late=5.0)
    held = sp.SurpyvalData(
        x=d["x"],
        c=d["c"],
        i=d["i"].tolist(),
        # (an entry is on an item's first row)
        tl=np.where(np.diff(d["i"], prepend=-1) != 0, d["tl"], -np.inf),
        Z=d["Z"],
    )
    d.pop("cluster")
    np.testing.assert_allclose(
        RecurrentCoxFrailty.fit(held).params,
        RecurrentCoxFrailty.fit(**d).params,
        rtol=1e-9,
    )


def test_an_aliased_column(data):
    Z = np.column_stack([data["Z"], np.ones(data["x"].size)])
    with pytest.warns(UserWarning):
        model = RecurrentCoxFrailty.fit(data["x"], Z, data["i"], data["c"])
    plain = RecurrentCoxFrailty.fit(**data)
    assert model.aliased.tolist() == [2]
    np.testing.assert_allclose(model.params[[0, 1, 3]], plain.params)
    assert model.aic() == pytest.approx(plain.aic())
    with pytest.warns(UserWarning):
        assert np.isnan(model.param_cb("coef_2")).all()


def test_clusters_that_differ_as_much_as_can_be_have_a_best_theta():
    """One item has every event, at each value of its covariate. The variance
    was searched up to 100, and said to have no finite maximum past it. It
    always has one: past any variance the likelihood falls in the end."""
    x = np.r_[np.arange(1.0, 21), 25, np.full(30, 25.0)]
    i = np.r_[np.zeros(21, int), np.arange(1, 31)]
    c = np.r_[np.zeros(20, int), 1, np.ones(30, int)]
    Z = np.r_[np.arange(21) % 3 == 0, i[21:] % 2 == 0].astype(float)
    model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c)
    assert model.maximum == "not proven" and model.theta > 100
    assert check_recurrent_cox_frailty(model).gap <= 1e-6
    for theta in (50.0, 100.0, 200.0, 1000.0):
        other = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=theta)
        assert other._neg_ll > model._neg_ll


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_a_group_without_events_is_refused(family):
    """The marginal likelihood of the clusters' counts keeps rising as the
    coefficient falls, for either frailty: that of the items without an
    event rises, and nothing else moves."""
    x = [2, 4, 9, 3, 9, 5, 7, 9, 9, 9]
    i = [1, 1, 1, 2, 2, 3, 3, 3, 4, 5]
    c = [0, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    Z = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    with pytest.raises(NoFiniteMaximumError, match="column.* 0 of Z.*lowest"):
        RecurrentCoxFrailty.fit(x, Z, i=i, c=c, family=family)
    with pytest.raises(NoFiniteMaximumError):
        RecurrentCoxFrailty.fit(x, Z, i=i, c=c, family=family, theta=0.5)
    # Fitted where that is asked for, as a bootstrap does
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, family=family)
    assert model.maximum == "no finite maximum"
    # Counts 2, 1, 2 over a cumulative baseline of 5 / 3 in both groups
    values = [
        sum(
            float(np.sum(mixed_poisson_log_moment(D, A, 0.5, family)))
            for D, A in (
                (np.array([2.0, 1.0, 2.0]), np.full(3, 5 / 3)),
                (np.zeros(2), np.full(2, np.exp(beta) * 5 / 3)),
            )
        )
        for beta in (0.0, -2.0, -4.0, -8.0)
    ]
    assert np.all(np.diff(values) > 0)


BAD = {
    "one item": ({"i": np.zeros(7, int)}, "at least 2 clusters"),
    "a row's tl": ({"tl": [0, 1, 0, 0, 0, 0, 0]}, "changes within 1 item"),
    "tl after x": ({"tl": [3, 3, 3, 0, 0, 0, 0]}, "before their item's entry"),
    "event at tl": ({"tl": [2, 2, 2, 0, 0, 0, 0]}, "at their item's entry"),
    "negative tl": ({"tl": [-1, -1, -1, 0, 0, 0, 0]}, "negative entry"),
    "theta": ({"theta": -1.0}, "non-negative frailty variance"),
    "family": ({"family": "positive_stable"}, "not built here"),
    "ties": ({"tie_method": "exact"}, "tie_method"),
    "cluster": ({"cluster": {1: "a"}}, "names no cluster for 2 of the 3"),
    "a changing cluster": (
        {"cluster": [1, 2, 2, 2, 2, 3, 3]},
        "changes within item",
    ),
}


@pytest.mark.parametrize("case", BAD)
def test_refusals(case):
    good = {
        "x": [2, 4, 9, 3, 9, 5, 9],
        "Z": [0, 0, 0, 1, 1, 0, 0],
        "i": [1, 1, 1, 2, 2, 3, 3],
        "c": [0, 0, 1, 0, 1, 0, 1],
    }
    change, message = BAD[case]
    with pytest.raises(ValueError, match=message):
        RecurrentCoxFrailty.fit(**{**good, **change})


def test_the_bounds_not_offered(model):
    with pytest.raises(ValueError, match="not built"):
        model.cif_cb(5, [0, 0], method="lr")
    with pytest.raises(ValueError, match="frailty"):
        model.cif(5, [0, 0], frailty=-1.0)
