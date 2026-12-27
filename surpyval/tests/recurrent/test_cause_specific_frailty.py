"""``CauseSpecificFrailty``: several types of recurrent event on each item
and one gamma frailty of the item on all of them."""

import json
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import gamma, nbinom

import surpyval
from surpyval import SurpyvalData
from surpyval.recurrent import (
    HPP,
    CauseSpecificFrailty,
    CauseSpecificProportionalIntensity,
    CoxLewis,
    CrowAMSAA,
    Duane,
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.competing_risks.regression import (
    _cause_frailty_engine,
)
from surpyval.recurrent.regression import _separation
from surpyval.recurrent.regression._separation import Watched
from surpyval.tests.recurrent import _cause_frailty_sims as sims
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)

X = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60]
X += [5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
PUMP = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
MODE = [None if m == "-" else m for m in "aa-b--abaaba-baababa-a-"]
C = [int(v == 60) for v in X]


def _pumps(**kw):
    return CauseSpecificFrailty.fit(X, i=PUMP, c=C, e=MODE, **kw)


def _simulated(items=60, theta=0.8, seed=11):
    return sims.draw(np.random.default_rng(seed), items, theta)[0]


@pytest.fixture(scope="module")
def simulated():
    return CauseSpecificFrailty.fit(**_simulated(), baseline=CrowAMSAA)


# -- the likelihood ---------------------------------------------------------


def _by_integration(data, dists, params, theta):
    """The log-likelihood of the rows, each item's integrated over its
    frailty numerically. ``params`` maps a type to its baseline's
    parameters and its coefficients; an item is watched from its ``tl``
    to its last row."""
    x, i, c = (np.asarray(data[k]) for k in ("x", "i", "c"))
    e, Z = data["e"], np.asarray(data["Z"])
    tl = np.broadcast_to(data.get("tl", 0.0), x.shape)
    density = gamma(1 / theta, scale=theta).pdf
    total = 0.0
    for item in np.unique(i):
        rows = np.flatnonzero(i == item)
        start, end = tl[rows[0]], x[rows].max()
        exposure, log_rates = 0.0, 0.0
        for kind, dist in dists.items():
            base, beta = params[kind]
            rate = np.exp(Z[rows[0]] @ beta)
            before = dist.cif(start, *base) if start > 0 else 0.0
            exposure += rate * (dist.cif(end, *base) - before)
        n = 0
        for r in rows:
            if c[r] == 0:
                base, beta = params[e[r]]
                log_rates += np.log(dists[e[r]].iif(x[r], *base)) + (
                    Z[r] @ beta
                )
                n += 1
        # (in units of the integrand's mode, so quad sees it)
        shape, rate = n + 1 / theta, exposure + 1 / theta
        ends = gamma(shape, scale=1 / rate).ppf([1e-14, 0.5, 1 - 1e-14])
        value = sum(
            quad(
                lambda u: density(u) * u**n * np.exp(-u * exposure),
                a,
                b,
                epsabs=0,
                epsrel=1e-12,
                limit=200,
            )[0]
            for a, b in zip(ends[:-1], ends[1:])
        )
        total += log_rates + np.log(value)
    return total


def test_the_likelihood_is_the_integral_over_the_frailty():
    # Mixed baselines, delayed entry, different ends, items with no event
    # of one type or of any, at parameters that are not the estimate.
    data = _simulated(items=25)
    tl = np.where(data["i"] % 3 == 0, 0.5 * _firsts(data), 0.0)
    dists = {"leak": Duane, "seize": CoxLewis}
    model = CauseSpecificFrailty.fit(**data, tl=tl, baseline=dists)
    counts = model.frailties()["events"]
    assert (counts == 0).any()
    vector = np.array([1.2, 0.02, 0.3, -4.0, 0.01, -0.5, 0.7])
    assert model.parameter_names == [
        "leak: alpha",
        "leak: b",
        "leak: coef_0",
        "seize: alpha",
        "seize: beta",
        "seize: coef_0",
        "theta",
    ]
    params = {
        "leak": (vector[:2], vector[2:3]),
        "seize": (vector[3:5], vector[5:6]),
    }
    expected = _by_integration({**data, "tl": tl}, dists, params, 0.7)
    np.testing.assert_allclose(-model._neg_ll(vector), expected, rtol=1e-10)


def _firsts(data):
    """Each row's item's first time."""
    x, i = data["x"], data["i"]
    return np.array([x[i == k].min() for k in i])


def test_the_gradient_and_the_covariance(simulated):
    from surpyval.utils.linalg import scale_free_hessian

    lik, p = simulated._lik, simulated.params
    h = 1e-6 * np.maximum(np.abs(p), 1e-2)
    for at in (p, p * 1.1):
        numeric = [
            (lik.value(at + d) - lik.value(at - d)) / (2 * step)
            for d, step in zip(np.diag(h), h)
        ]
        np.testing.assert_allclose(lik.gradient(at), numeric, atol=1e-3)
    np.testing.assert_allclose(
        simulated.covariance(),
        np.linalg.inv(scale_free_hessian(lik.value, p)),
        rtol=1e-3,
        atol=1e-5,
    )


# -- what it reduces to -----------------------------------------------------


@pytest.mark.parametrize("baseline", (Duane, CrowAMSAA, CoxLewis))
def test_one_type_is_the_shared_frailty_process(baseline):
    data = _simulated()
    e = [None if k is None else "event" for k in data.pop("e")]
    got = CauseSpecificFrailty.fit(**data, e=e, baseline=baseline)
    ref = ProportionalIntensityNHPP.fit(
        **data, baseline=baseline, frailty="gamma"
    )
    k = len(baseline.parameter_names)
    order = [*range(k), k + 1, k]  # theta comes before its coefficients
    np.testing.assert_allclose(got.params, ref.params[order], rtol=1e-6)
    np.testing.assert_allclose(got.neg_ll(), ref.neg_ll(), rtol=1e-12)
    np.testing.assert_allclose(
        got.standard_errors(), ref.standard_errors()[order], rtol=1e-5
    )
    np.testing.assert_allclose(
        got.frailty_test()["statistic"],
        ref.frailty_test()["statistic"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        got.frailties().to_numpy(), ref.frailties().to_numpy(), rtol=1e-6
    )
    a, b = got.forecast([5.0, 20.0]), ref.forecast([5.0, 20.0])
    np.testing.assert_allclose(a.per_unit, b.per_unit, rtol=1e-6)
    np.testing.assert_array_equal(a.upper, b.upper)


def test_the_limit_theta_0_is_the_model_without_frailty():
    data = _simulated()
    model = CauseSpecificFrailty.fit(**data, baseline=CrowAMSAA)
    apart = CauseSpecificProportionalIntensity.fit(**data, baseline=CrowAMSAA)
    parts = [apart.models[k] for k in apart.event_types]
    vector = np.concatenate([np.r_[m.params, m.coeffs] for m in parts])
    for theta in (0.0, 1e-13, 1e-9):
        np.testing.assert_allclose(
            model._neg_ll(np.r_[vector, theta]), apart.neg_ll(), rtol=1e-8
        )
    np.testing.assert_allclose(model._ll_null, -apart.neg_ll(), rtol=1e-10)
    statistic = 2 * (apart.neg_ll() - model.neg_ll())
    table = model.frailty_test()
    np.testing.assert_allclose(table["statistic"], statistic, rtol=1e-8)
    from scipy.stats import chi2

    np.testing.assert_allclose(table["p"], chi2.sf(statistic, 1) / 2)


def _against():
    """Items alike in total, each prone to one type and spared the
    other."""
    x, i, e, c = [], [], [], []
    for item in range(12):
        prone, spared = ("a", "b") if item % 2 else ("b", "a")
        times = 60 * (np.arange(5) + 0.5 + 0.03 * item) / 5.5
        x += [*times, 60.0]
        e += [prone] * 4 + [spared, None]
        c += [0] * 5 + [1]
        i += [item] * 6
    return {"x": x, "i": i, "c": c, "e": e}


def test_types_against_each_other_give_theta_0():
    data = _against()
    with pytest.warns(UserWarning, match="against each other") as caught:
        model = CauseSpecificFrailty.fit(
            **data, Z=np.array(data["i"]) // 2 % 2, baseline=CrowAMSAA
        )
    assert len(caught) == 1
    assert model.theta == 0 and model.maximum == "verified"
    apart = CauseSpecificProportionalIntensity.fit(
        **data, Z=np.array(data["i"]) // 2 % 2, baseline=CrowAMSAA
    )
    np.testing.assert_allclose(
        model.params[:2], apart.models["a"].params, rtol=1e-5
    )
    np.testing.assert_allclose(model.neg_ll(), apart.neg_ll(), rtol=1e-10)
    # The model without frailty throughout
    test = model.frailty_test()
    assert test["statistic"].iloc[0] == 0 and test["p"].iloc[0] == 1
    assert (model.frailties()["frailty"] == 1).all()
    assert model.expected_frailty(30.0, 9, [0]) == 1
    assert model.correlation(60.0, [0], "a", "b") == 0
    assert np.isnan(model.param_cb("theta")).all()
    assert np.isnan(model.standard_errors()[-1])
    assert np.isfinite(model.standard_errors()[:-1]).all()
    assert np.isnan(model.correlation_cb(60.0, [0], "a", "b")).all()
    assert np.isfinite(model.cif_cb(60.0, [0], "a")).all()
    # The likelihood ratio has an upper end all the same
    for lo, hi in (
        model.param_cb("theta", method="lr"),
        model.correlation_cb(60.0, [0], "a", "b", method="lr"),
    ):
        assert lo == 0 < hi < 1


# -- the estimates ----------------------------------------------------------


def test_recovery():
    # 1500 items from the definition: every estimate within four standard
    # errors of the truth (seed and size fixed beforehand).
    data = _simulated(items=1500, theta=0.6, seed=20261224)
    model = CauseSpecificFrailty.fit(**data, baseline=CrowAMSAA)
    assert model.maximum in PASSED_CHECKS
    truth = np.r_[sims.TRUTH, 0.6]
    z = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(z) < 4), z


def test_a_type_without_events_of_a_covariate_has_no_maximum():
    e = [None if k is None else "a" for k in MODE]
    e[3] = "b"  # one bearing failure, of pump 2
    Z = [float(k in (4, 5)) for k in PUMP]
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' for 'b' runs"):
        CauseSpecificFrailty.fit(X, Z, PUMP, C, e=e, baseline=HPP)
    with fit_anyway(), pytest.warns(UserWarning) as caught:
        model = CauseSpecificFrailty.fit(X, Z, PUMP, C, e=e, baseline=HPP)
    assert any("finite maximum" in str(w.message) for w in caught)
    assert model.maximum == "no finite maximum"


def test_a_type_at_the_end_of_the_watch_has_no_maximum():
    # Every bearing failure is at the end of what any pump was watched to:
    # a power law's shape runs off, whatever the frailty. A constant rate's
    # fit is there.
    e = [None if k is None else "a" for k in MODE]
    x, i, c, e = [*X, 60, 60], [*PUMP, 7, 8], [*C, 0, 0], [*e, "b", "b"]
    with pytest.raises(NoFiniteMaximumError, match="'b' runs off.*HPP"):
        CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=CrowAMSAA)
    model = CauseSpecificFrailty.fit(
        x, i=i, c=c, e=e, baseline={"a": CrowAMSAA, "b": HPP}
    )
    assert model.maximum == "verified"


def test_the_run_offs_are_those_of_a_process_without_the_frailty():
    """The directions along which one type's likelihood never falls are
    those of the proportional intensity process of its events, whose test
    (``test_covariates_no_maximum.py``) is against a direct search. The
    items' windows and events here are random."""
    rng = np.random.default_rng(17)
    ran_off = set()
    for _ in range(300):
        n = rng.integers(2, 6)
        end = rng.integers(2, 6, n).astype(float)
        start = np.where(rng.random(n) < 0.3, 1.0, 0.0)
        Z = rng.integers(0, 2, (n, 2)).astype(float)
        of = rng.integers(0, n, rng.integers(1, 5))
        times = rng.integers(start[of] + 1, end[of] + 1).astype(float)
        history = SimpleNamespace(
            start=start, end=end, Z=Z, times=[times], event_Z=[Z[of]]
        )
        kept = np.arange(rng.integers(1, 3))
        watched = Watched(start, end, Z[:, kept], times, Z[of][:, kept])
        for line in (None, "time", "log time"):
            alone = _separation._running_off(watched, True, line)
            found = _cause_frailty_engine._running_off(history, 0, line, kept)
            assert (alone is None) == (found is None)
            if alone is not None:
                assert (alone[0] != "covariates") == found[0]
                np.testing.assert_array_equal(alone[1], found[1])
                ran_off.add((line, alone[0]))
    assert {("log time", "end"), ("time", "shape")} <= ran_off


def test_an_aliased_column():
    Z = np.column_stack([np.array(PUMP) % 2, np.full(len(X), 3.0)])
    with pytest.warns(UserWarning, match="constant") as caught:
        model = CauseSpecificFrailty.fit(X, Z, PUMP, C, e=MODE, baseline=HPP)
    assert len(caught) == 1
    assert model.aliased.tolist() == [1]
    ref = CauseSpecificFrailty.fit(X, Z[:, 0], PUMP, C, e=MODE, baseline=HPP)
    np.testing.assert_allclose(model.coeffs[:, 0], ref.coeffs[:, 0], rtol=1e-6)
    np.testing.assert_allclose(
        model.cif_cb(50, [1, 3], "a"), ref.cif_cb(50, [1], "a"), rtol=1e-6
    )
    with pytest.warns(UserWarning):
        assert np.isnan(model.param_cb("a: coef_1")).all()


def test_the_rows_of_a_surpyval_data_in_any_order():
    # With and without covariates, items' rows interleaved.
    data = _simulated(items=30)
    order = np.argsort(np.lexsort((data["i"], data["x"])))
    rows = {k: np.asarray(v, dtype=object) for k, v in data.items()}
    shuffled = np.argsort(order)
    for with_Z in (True, False):
        plain = dict(data) if with_Z else {**data, "Z": None}
        ref = CauseSpecificFrailty.fit(**plain, baseline=CrowAMSAA)
        held = SurpyvalData(
            x=rows["x"][shuffled].astype(float),
            c=rows["c"][shuffled].astype(int),
            i=rows["i"][shuffled].tolist(),
            e=rows["e"][shuffled].tolist(),
            Z=data["Z"][shuffled] if with_Z else None,
        )
        got = CauseSpecificFrailty.fit(held, baseline=CrowAMSAA)
        np.testing.assert_allclose(got.params, ref.params, rtol=1e-8)
        assert got.item_ids == ref.item_ids


def test_from_a_data_frame():
    log = pd.DataFrame({"t": X, "pump": PUMP, "end": C, "mode": MODE})
    log["load"] = log["pump"] % 2.0
    got = CauseSpecificFrailty.fit_from_df(
        log, "t", "load", "mode", "pump", "end", baseline=HPP
    )
    ref = CauseSpecificFrailty.fit(
        X, log[["load"]], PUMP, C, e=MODE, baseline=HPP
    )
    np.testing.assert_array_equal(got.params, ref.params)
    assert got.parameter_names == ref.parameter_names
    assert got.feature_names == ["load"] == ref.feature_names
    assert got.parameter_names[1] == "a: load"
    with pytest.raises(ValueError, match="e_col"):
        CauseSpecificFrailty.fit_from_df(log, "t", i_col="pump")


# -- predictions ------------------------------------------------------------


def test_marginal_and_conditional():
    model = _pumps(baseline={"a": CrowAMSAA, "b": HPP})
    x = np.array([10.0, 40.0, 60.0])
    a, b = model.cif(x, event="a"), model.cif(x, event="b")
    np.testing.assert_allclose(model.total_cif(x), a + b)
    np.testing.assert_allclose(
        model.total_iif(x), model.iif(x, event="a") + model.iif(x, event="b")
    )
    np.testing.assert_allclose(model.cif(x, event="a", frailty=1.7), 1.7 * a)
    table = model.frailties()
    for item in (3, 5):
        u = table["frailty"][item]
        np.testing.assert_allclose(model.cif(x, event="b", item=item), u * b)
        np.testing.assert_allclose(
            model.total_iif(x, item=item), u * model.total_iif(x)
        )
        np.testing.assert_allclose(
            model.expected_frailty(60.0, table["events"][item]), u
        )
    # The frailty given a history, integrated numerically
    theta, L, n = model.theta, float(model.total_cif(60.0)), 7
    prior = gamma(1 / theta, scale=theta).pdf

    def moment(k):
        return quad(lambda u: prior(u) * u ** (n + k) * np.exp(-u * L), 0, 30)[
            0
        ]

    np.testing.assert_allclose(
        table["frailty"][5], moment(1) / moment(0), rtol=1e-7
    )


def test_the_correlation_is_that_of_the_counts(simulated):
    model, z, at = simulated, 1.0, 70.0
    rng = np.random.default_rng(3)
    theta = model.theta
    u = rng.gamma(1 / theta, theta, 400_000)
    counts = [
        rng.poisson(u * float(model.cif(at, [z], k))) for k in sims.TYPES
    ]
    got = float(model.correlation(at, [z], "leak", "seize"))
    # (the standard error of a sample correlation is below 1 / sqrt(n))
    assert abs(np.corrcoef(*counts)[0, 1] - got) < 5 / np.sqrt(u.size)
    assert model.correlation(at, [z], "seize", "leak") == got
    assert model.correlation(0.0, [z], "seize", "leak") == 0


def test_the_forecast_at_known_parameters_is_negative_binomial():
    model = _pumps(baseline=HPP)
    rates = dict(zip("ab", model.params[:2]))
    table, theta = model.frailties(), model.theta
    # One fitted item, of one type and of both
    for event, rate in (("a", rates["a"]), (None, sum(rates.values()))):
        got = model.forecast(
            [10.0, 30.0], age=[60.0], event=event, item=[4], uncertainty=None
        )
        shape = 1 / theta + table["events"][4]
        u = table["frailty"][4]
        mean = u * rate * np.array([10.0, 30.0])
        np.testing.assert_allclose(got.expected, mean)
        p = shape / (shape + mean)
        np.testing.assert_allclose(got.variance, nbinom(shape, p).var())
        np.testing.assert_array_equal(got.lower, nbinom(shape, p).ppf(0.025))
        np.testing.assert_array_equal(got.upper, nbinom(shape, p).ppf(0.975))
    # The fitted items, each from its own end
    fleet = model.forecast(20.0)
    a, b = (model.forecast(20.0, event=k) for k in "ab")
    np.testing.assert_allclose(a.per_unit + b.per_unit, fleet.per_unit)
    np.testing.assert_allclose(
        fleet.per_unit[:, 0],
        table["frailty"].to_numpy() * 20 * sum(rates.values()),
    )
    whole = surpyval.forecast(model, horizon=20.0)
    np.testing.assert_array_equal(whole.expected, fleet.expected)
    np.testing.assert_array_equal(whole.upper, fleet.upper)
    # A new item has the frailty distribution itself
    new = model.forecast(20.0, age=[0.0], event="a")
    np.testing.assert_allclose(new.expected, 20 * rates["a"])


def test_the_forecast_carries_the_fits_uncertainty():
    model, ahead = _pumps(baseline=HPP), np.array([10.0, 30.0])
    a, b, theta = model.params
    cov = model.covariance()
    for event, rate, grad in (
        ("a", a, [1.0, 0.0, 0.0]),
        (None, a + b, [1.0, 1.0, 0.0]),
    ):
        # A new item: its mean count ahead m W, log W normal with the
        # standard error of the log of the rate, times a gamma frailty
        s2 = np.array(grad) @ cov @ grad / rate**2
        m = rate * ahead
        got = model.forecast(ahead, age=[0.0], event=event)
        assert got.uncertainty == "fit"
        np.testing.assert_allclose(got.expected, m)
        first, second = m * np.exp(s2 / 2), m**2 * np.exp(2 * s2)
        np.testing.assert_allclose(
            got.variance, first + (1 + theta) * second - first**2, rtol=1e-6
        )
        known = model.forecast(ahead, age=[0.0], event=event, uncertainty=None)
        assert known.uncertainty is None
        assert (
            np.all(got.upper >= known.upper) and got.upper[1] > known.upper[1]
        )
    # A fitted item's exposure moves with the parameters too: its expected
    # count is u rate h, u = (1 / theta + n) / (1 / theta + (a + b) 60)
    n = model.frailties()["events"][4]

    def log_mean(p):
        return np.log(
            (1 / p[2] + n) / (1 / p[2] + (p[0] + p[1]) * 60.0) * p[0] * 30.0
        )

    step = 1e-6 * model.params
    slope = [
        (log_mean(model.params + d) - log_mean(model.params - d)) / (2 * d[j])
        for j, d in enumerate(np.diag(step))
    ]
    s2 = np.array(slope) @ cov @ slope
    got = model.forecast(30.0, age=[60.0], event="a", item=[4])
    m, shape = np.exp(log_mean(model.params)), 1 / theta + n
    first, second = m * np.exp(s2 / 2), m**2 * np.exp(2 * s2)
    np.testing.assert_allclose(
        got.variance, first + (1 + 1 / shape) * second - first**2, rtol=1e-6
    )


# -- bounds -----------------------------------------------------------------


def test_the_wald_bounds_are_the_delta_method(simulated):
    # d log cif by hand for a Crow-AMSAA baseline (t / alpha) ** beta
    model, t = simulated, 45.0
    alpha, beta = model.params[:2]
    grad = np.zeros(7)
    grad[:3] = -beta / alpha, np.log(t / alpha), 1.0
    se = np.sqrt(grad @ model.covariance() @ grad)
    value = float(model.cif(t, [1.0], "leak"))
    np.testing.assert_allclose(
        model.cif_cb(t, [1.0], "leak"),
        value * np.exp(np.array([-1, 1]) * 1.959963984540054 * se),
        rtol=1e-6,
    )
    twice = model.cif_cb(t, [1.0], "leak", frailty=2.0)
    np.testing.assert_allclose(twice, 2 * model.cif_cb(t, [1.0], "leak"))


def test_the_likelihood_ratio_bounds():
    from scipy.optimize import minimize
    from scipy.stats import chi2

    model = _pumps(baseline=HPP)
    crit = chi2.ppf(0.9, 1)

    def profile(theta):
        # (at a given theta each rate is searched on its log)
        return minimize(
            lambda u: model._neg_ll(np.r_[np.exp(u), theta]),
            np.log(model.params[:2]),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        ).fun

    lo, hi = model.param_cb("theta", alpha_ci=0.1, method="lr")
    for end in (lo, hi):
        deviance = 2 * (profile(end) - model.neg_ll())
        np.testing.assert_allclose(deviance, crit, rtol=1e-4)
    cb = model.cif_cb(60.0, event="a", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(
        cb,
        60 * model.param_cb("a: lambda", alpha_ci=0.1, method="lr"),
        rtol=1e-6,
    )
    # At a rate's scale the counts' correlation has its own region
    r = float(model.correlation(60.0, event="a", other="b"))
    low, high = model.correlation_cb(
        60.0, event="a", other="b", alpha_ci=0.1, method="lr"
    )
    assert 0 < low < r < high < 1
    one = model.correlation_cb(
        60.0, event="a", other="b", alpha_ci=0.05, method="lr", bound="lower"
    )
    np.testing.assert_allclose(one, low, rtol=1e-5)


@pytest.mark.parametrize("bound", ("two-sided", "lower", "upper"))
def test_a_level_past_the_tested_ones_warns_at_the_callers_line(bound):
    # Once, of each method, whether or not it shares a helper with others.
    model = _pumps(baseline=HPP)
    kw = {"alpha_ci": 0.005, "bound": bound, "method": "lr"}
    calls = (
        lambda: model.cif_cb(60.0, event="a", **kw),
        lambda: model.iif_cb(60.0, event="a", **kw),
        lambda: model.total_cif_cb([30.0, 60.0], **kw),
        lambda: model.total_iif_cb(60.0, **kw),
        lambda: model.correlation_cb(60.0, event="a", other="b", **kw),
        lambda: model.param_cb("theta", **kw),
    )
    for call in calls:
        with pytest.warns(UserWarning, match="tested up to 99%") as caught:
            call()
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert caught[0].lineno == call.__code__.co_firstlineno
    # At 99% nothing is said, nor by another kind past it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cif_cb(60.0, event="a", **{**kw, "alpha_ci": 0.01})
        model.cif_cb(60.0, event="a", **{**kw, "method": "wald"})


def test_a_confidence_given_for_alpha_ci_warns_at_the_callers_line():
    model = _pumps(baseline=HPP)
    for call in (
        lambda: model.cif_cb(60.0, event="a", alpha_ci=0.95),
        lambda: model.iif_cb(60.0, event="a", alpha_ci=0.95),
        lambda: model.total_cif_cb(60.0, alpha_ci=0.95),
        lambda: model.total_iif_cb(60.0, alpha_ci=0.95),
        lambda: model.correlation_cb(
            60.0, event="a", other="b", alpha_ci=0.95
        ),
        lambda: model.param_cb("theta", alpha_ci=0.95),
        lambda: model.frailties(alpha_ci=0.95),
        lambda: model.forecast(5.0, alpha_ci=0.95),
    ):
        with pytest.warns(UserWarning, match="significance level") as caught:
            call()
        assert len(caught) == 1
        assert caught[0].filename == __file__
    for name in ("cif_cb", "total_iif_cb"):
        with pytest.raises(ValueError, match="between 0 and 1"):
            kw = {"event": "a"} if name == "cif_cb" else {}
            getattr(model, name)(60.0, alpha_ci=1.5, **kw)


@pytest.mark.filterwarnings("ignore")
def test_the_bootstrap_draws_whole_items():
    # A resample without an event of type b has a rate of 0 for it
    e = [None if k is None else "a" for k in MODE]
    e[3] = "b"
    model = CauseSpecificFrailty.fit(X, i=PUMP, c=C, e=e, baseline=HPP)
    options = {"method": "bootstrap", "n_boot": 60, "random_state": 1}
    lo, hi = model.cif_cb(60.0, event="b", **options)
    assert lo == 0 < hi
    lo, hi = model.total_cif_cb(60.0, **options)
    assert lo < model.total_cif(60.0) < hi
    # The mean of the resampled items' counts, at HPP rates and one end
    from surpyval._bootstrap import Resample

    picked = np.array([4, 4, 0, 2, 2, 5])
    fit = model._resampling().refit(Resample(np.ones(len(X)), picked))
    assert len(fit.item_ids) == 6
    counts = np.array([2, 1, 0, 6, 7, 1.0])[picked]
    np.testing.assert_array_equal(fit.item_events, counts)
    np.testing.assert_allclose(fit.params[0], counts.sum() / 360)


# -- saving -----------------------------------------------------------------


def test_saving_and_pickling(simulated):
    model = simulated
    text = json.dumps(model.to_dict(), allow_nan=False)
    restored = surpyval.from_dict(json.loads(text))
    copied = pickle.loads(pickle.dumps(model))
    x, Z = [20.0, 70.0], [1.0]
    for again in (restored, copied):
        assert type(again) is CauseSpecificFrailty
        assert again.parameter_names == model.parameter_names
        for name in ("cif", "iif", "cif_cb", "iif_cb"):
            np.testing.assert_array_equal(
                getattr(again, name)(x, Z, "seize"),
                getattr(model, name)(x, Z, "seize"),
            )
        pd.testing.assert_frame_equal(again.frailties(), model.frailties())
        np.testing.assert_array_equal(
            again.forecast(9.0, age=[50.0], Z=Z, item=[3]).expected,
            model.forecast(9.0, age=[50.0], Z=Z, item=[3]).expected,
        )
    assert copied.neg_ll() == model.neg_ll()
    with pytest.raises(ValueError, match="refit"):
        restored.neg_ll()
    with pytest.raises(ValueError, match="refit the model"):
        restored.cif_cb(x, Z, "leak", method="lr")
    with pytest.raises(ValueError, match="age is required"):
        restored.forecast(5.0)


def test_labels_that_are_tuples_or_read_alike():
    names = {"a": ("seal", 1), "b": ("seal", 2)}
    e = [names.get(k) for k in MODE]
    model = CauseSpecificFrailty.fit(X, i=PUMP, c=C, e=e, baseline=HPP)
    again = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.cif(9.0, event=("seal", 2)) == model.cif(
        9.0, event=("seal", 2)
    )
    names = {"a": 1, "b": "1"}
    e = [names.get(k) for k in MODE]
    model = CauseSpecificFrailty.fit(X, i=PUMP, c=C, e=e, baseline=HPP)
    assert model.parameter_names == ["1: lambda", "'1': lambda", "theta"]


# -- refusals ---------------------------------------------------------------


@pytest.mark.parametrize(
    "change, said",
    (
        ({"e": None}, "event type of each failure"),
        ({"i": None}, "pass the item of each row"),
        (
            {"i": [1] * len(X), "c": [0] * len(X), "e": ["a"] * len(X)},
            "2 items",
        ),
        ({"tr": 100.0}, "right truncation"),
        ({"baseline": "HPP"}, "HPP, Duane, CrowAMSAA or CoxLewis"),
        ({"baseline": surpyval.Weibull}, "HPP, Duane"),
        ({"baseline": {"a": HPP}}, "none for \\['b'\\]"),
        ({"baseline": {"a": HPP, "b": HPP, "d": HPP}}, "leave it out"),
        ({"init": [1.0]}, "3 values"),
        ({"init": [1.0, 1.0, 0.0]}, "above 0"),
    ),
)
def test_fit_refuses(change, said):
    kw = {"i": PUMP, "c": C, "e": MODE, "baseline": HPP, **change}
    with pytest.raises(ValueError, match=said):
        CauseSpecificFrailty.fit(X, **kw)


def test_fit_refuses_counts_in_an_interval():
    x = [[0, 5], [5, 9], [0, 7], [7, 9]]
    with pytest.raises(ValueError):
        CauseSpecificFrailty.fit(x, i=[1, 1, 2, 2], c=[2] * 4, e=["a"] * 4)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_fit_refuses_an_event_without_a_type():
    e = list(MODE)
    e[0] = None
    with pytest.raises(ValueError, match="1 event.*no event type"):
        CauseSpecificFrailty.fit(X, i=PUMP, c=C, e=e)


def test_predictions_refuse():
    model = _pumps(baseline=HPP)
    for call, said in (
        (lambda: model.cif(5), "pass `event`"),
        (lambda: model.cif(5, event="z"), "Unknown cause 'z'"),
        (lambda: model.cif(5, [1.0], "a"), "'Z' is not taken"),
        (lambda: model.cif(5, event="a", item=9), "not an item of the fit"),
        (
            lambda: model.cif(5, event="a", item=1, frailty=2),
            "not both",
        ),
        (lambda: model.cif(5, event="a", frailty=-1), "0 or more"),
        (lambda: model.cif([5, 6], event="a", frailty=[1, 2, 3]), "per time"),
        (lambda: model.correlation(5, event="a"), "'other' is needed"),
        (
            lambda: model.correlation(5, event="a", other="a"),
            "same event type",
        ),
        (
            lambda: model.correlation(5, event="a", other="z"),
            "Give 'other' one",
        ),
        (lambda: model.expected_frailty(5, 1.5), "whole number"),
        (lambda: model.expected_frailty([5, 6], [1, 2, 3]), "one per age"),
        (lambda: model.param_cb("lambda"), "Unknown parameter"),
        (lambda: model.cif_cb(5, event="a", method="exact"), "method"),
        (lambda: CauseSpecificFrailty.fit_bayes(X), "no fit_bayes"),
    ):
        with pytest.raises(ValueError, match=said):
            call()


def test_repr_and_coefficients(simulated):
    text = repr(simulated)
    assert "leak" in text and "theta" in text and "one per item" in text
    table = simulated.coefficients()
    np.testing.assert_allclose(table["coef"], simulated.coeffs.ravel())
    np.testing.assert_allclose(
        table["se(coef)"], simulated.standard_errors()[[2, 5]]
    )
    assert list(table.index.names) == ["event", "covariate"]
