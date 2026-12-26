"""The bounds on a Cox model's coefficients (``CoxPH.param_cb``) and
quantiles (``quantile_cb``), against answers worked out here (#1602)."""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.datasets import load_rossi_static
from surpyval.univariate.regression.proportional_hazards import _cox_bootstrap
from surpyval.utils.no_maximum import fit_anyway

pytestmark = pytest.mark.filterwarnings(
    # (fits and refits whose coefficients run off, and bounds left open)
    "ignore::UserWarning",
    "ignore::RuntimeWarning",
)


def _sample(seed):
    """A random sample: ties, delayed entry and strata in some, few events
    in some (so that a coefficient may run off)."""
    rng = np.random.default_rng([1602, seed])
    n, p = int(rng.integers(8, 60)), int(rng.integers(1, 4))
    binary = rng.random(p) < 0.5
    Z = np.where(binary, rng.integers(0, 2, (n, p)), rng.normal(size=(n, p)))
    t = rng.exponential(np.exp(-Z @ rng.normal(size=p)))
    if rng.random() < 0.4:
        t = np.ceil(4 * t) / 4
    end = rng.exponential(2 * np.median(t), n)
    x, c = np.minimum(t, end), (t > end).astype(int)
    kwargs = {"tie_method": ("efron", "breslow")[seed % 2]}
    if rng.random() < 0.3:
        kwargs["tl"] = x * rng.uniform(0, 0.8, n)
    if rng.random() < 0.3:
        kwargs["strata"] = rng.integers(0, 2, n)
    return x, Z, c, kwargs


def _neg_ll(model, x, Z, c, kwargs):
    """The negative log partial likelihood of the sample, summed over its
    deaths as it is defined."""
    n = x.size
    tl = kwargs.get("tl", np.full(n, -np.inf))
    strata = kwargs.get("strata", np.zeros(n))
    deaths = []
    for s, t in {(strata[i], x[i]) for i in np.flatnonzero(c == 0)}:
        dead = (x == t) & (c == 0) & (strata == s)
        deaths.append((dead, (x >= t) & (tl < t) & (strata == s)))

    def value(beta):
        eta = Z @ beta
        out = 0.0
        for dead, risk in deaths:
            top = eta[risk].max()
            R = np.exp(eta[risk] - top).sum()
            D, d = np.exp(eta[dead] - top).sum(), int(dead.sum())
            down = np.arange(d) / d * (kwargs["tie_method"] == "efron")
            out += np.sum(np.log(R - down * D) + top) - eta[dead].sum()
        return out

    return value


def _profile(neg_ll, start, j, value):
    """The least of ``neg_ll`` with coefficient ``j`` at ``value``, over
    the others: a general minimiser, which knows nothing of the model, from
    two starts, and Nelder and Mead's search from where it stops."""
    others = [k for k in range(start.size) if k != j]
    if not others:
        return neg_ll(np.array([value]))

    def at(b):
        full = np.empty(start.size)
        full[j], full[others] = value, b
        return neg_ll(full)

    best = np.inf
    for first in (np.zeros(len(others)), np.clip(start[others], -20, 20)):
        res = minimize(at, first, method="BFGS", options={"gtol": 1e-9})
        res = minimize(
            at,
            res.x,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 4000},
        )
        best = min(best, res.fun)
    return best


@pytest.mark.parametrize("seed", range(12))
def test_lr_bound_is_where_the_profile_crosses(seed):
    x, Z, c, kwargs = _sample(seed)
    model = sp.CoxPH.fit(x, Z, c=c, **kwargs)
    neg_ll = _neg_ll(model, x, Z, c, kwargs)
    params = np.asarray(model.params)
    best = neg_ll(params)
    assert best == pytest.approx(model.neg_ll(), abs=1e-8)
    for alpha in (0.2, 0.01):
        crit = chi2.ppf(1 - alpha, 1)
        got = model.param_cb("coef_0", alpha_ci=alpha, method="lr")
        for end, side in zip(got, (-1, 1)):
            if np.isfinite(end):
                deviance = 2 * (_profile(neg_ll, params, 0, end) - best)
                # (the fit is short of a maximum that is at infinity)
                assert deviance == pytest.approx(crit, abs=1e-4)
                assert (end - params[0]) * side > 0
            else:
                assert end == side * np.inf
                far = params[0] + side * np.array([5.0, 50.0])
                for value in far:
                    found = _profile(neg_ll, params, 0, value)
                    assert 2 * (found - best) < crit


def test_lr_bound_of_a_group_with_no_failure_is_exact():
    # One failure among 3 at risk without the covariate and 5 with it: the
    # likelihood of b is 1 / (3 + 5 e^b), best at minus infinity (which fit
    # refuses, and a bootstrap's refits keep)
    x = np.r_[1.0, np.full(7, 2.0)]
    c, Z = np.r_[0, np.ones(7)], np.r_[np.zeros(3), np.ones(5)]
    with fit_anyway():
        model = sp.CoxPH.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"
    crit = chi2.ppf(0.95, 1)
    exact = np.log((np.exp(crit / 2) - 1) * 3 / 5)
    got = model.param_cb("coef_0", method="lr")
    assert got[0] == -np.inf
    # (measured from the fit, whose exp(b) is not quite 0)
    assert got[1] == pytest.approx(exact, abs=1e-6)
    one = model.param_cb("coef_0", 0.025, "upper", "lr")
    assert one[0] == pytest.approx(got[1], abs=1e-8)
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(model.param_cb("coef_0")).all()


def test_every_tie_method_has_its_own_ratio():
    x, Z, c, _ = _sample(3)
    x = np.ceil(3 * x) / 3
    for ties in ("exact", "kalbfleisch-prentice"):
        model = sp.CoxPH.fit(x, Z, c=c, tie_method=ties)
        params = np.asarray(model.params)
        got = model.param_cb("coef_0", method="lr")
        for end in got[np.isfinite(got)]:
            found = _profile(model.neg_ll_of, params, 0, end)
            deviance = 2 * (found - model.neg_ll())
            assert deviance == pytest.approx(chi2.ppf(0.95, 1), abs=1e-5)


def test_wald_bound_is_that_of_the_summary():
    df = load_rossi_static()
    x, c = df["week"].values, 1 - df["arrest"].values
    model = sp.CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
    table = model.summary(alpha_ci=0.1)
    ends = table[["coef lower 90%", "coef upper 90%"]].values
    for k, name in enumerate(model.parameter_names):
        assert model.param_cb(name, 0.1) == pytest.approx(ends[k], rel=1e-12)
    z = norm.isf(0.05)
    se = model.standard_errors()[1]
    assert model.param_cb("coef_1", 0.05, "upper") == pytest.approx(
        model.params[1] + z * se
    )


def test_lr_bound_of_a_firth_fit_is_that_of_its_summary():
    x, Z, c, kwargs = _sample(4)
    kwargs = {k: v for k, v in kwargs.items() if k != "tie_method"}
    model = sp.CoxPH.fit(x, Z, c=c, firth=True, **kwargs)
    for alpha in (0.05, 0.2):
        # (the summary is at the level of the fit, the bound at any)
        fit = sp.CoxPH.fit(x, Z, c=c, firth=True, alpha_ci=alpha, **kwargs)
        for k, name in enumerate(model.parameter_names):
            got = model.param_cb(name, alpha, method="lr")
            want = [fit.firth.lower[k], fit.firth.upper[k]]
            assert got == pytest.approx(want, rel=1e-6)


@pytest.fixture(scope="module")
def rossi():
    df = load_rossi_static().iloc[:150]
    x, c = df["week"].values, 1 - df["arrest"].values
    return x, df[["fin", "age"]].values.astype(float), c


def test_bootstrap_bounds_are_those_of_the_refits(rossi):
    x, Z, c = rossi
    model = sp.CoxPH.fit(x, Z, c=c)
    rng = np.random.default_rng(5)
    resampling = _cox_bootstrap.cox_resampling(model)
    refits = []
    for _ in range(99):
        k = resampling.draw(rng).drawn
        refits.append(sp.CoxPH.fit(x[k], Z[k], c=c[k]))
    b = np.sort([fit.params[1] for fit in refits])
    # (n + 1) p = 5 and 95 of the sorted refits
    got = model.param_cb("coef_1", 0.1, "two-sided", "bootstrap", 99, 5)
    assert got == pytest.approx(b[[4, 94]], abs=1e-7)
    row = [0.0, 25.0]
    q = np.sort([np.nan_to_num(f.qf(0.2, row), nan=np.inf) for f in refits])
    want = q[[4, 94]]
    got = model.quantile_cb(
        0.2, row, alpha_ci=0.1, method="bootstrap", n_boot=99, random_state=5
    )
    assert got == pytest.approx(
        np.where(np.isinf(want), np.nan, want), nan_ok=True
    )


def test_bca_bound_is_efron_s(rossi):
    x, Z, c = (v[:70] for v in rossi)
    model = sp.CoxPH.fit(x, Z, c=c)
    n = x.size
    rng = np.random.default_rng(5)
    resampling = _cox_bootstrap.cox_resampling(model)
    drawn = [resampling.draw(rng).drawn for _ in range(199)]
    b = np.sort([sp.CoxPH.fit(x[k], Z[k], c=c[k]).params[1] for k in drawn])
    z0 = norm.ppf(np.mean(b < model.params[1]))
    out = []
    for i in range(n):
        k = np.delete(np.arange(n), i)
        out.append(sp.CoxPH.fit(x[k], Z[k], c=c[k]).params[1])
    u = np.mean(out) - np.array(out)
    a = np.sum(u**3) / (6 * np.sum(u**2) ** 1.5)
    z = z0 + norm.ppf([0.05, 0.95])
    level = norm.cdf(z0 + z / (1 - a * z))
    rank = level * 200
    want = np.interp(rank, np.arange(1, 200), b)
    got = model.param_cb("coef_1", 0.1, "two-sided", "bca", 199, 5)
    assert got == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("bound_type", ["log-log", "log", "plain"])
@pytest.mark.parametrize("seed", [2, 5, 7])
def test_quantile_bound_is_the_times_the_curve_s_bounds_hold(seed, bound_type):
    x, Z, c, kwargs = _sample(seed)
    model = sp.CoxPH.fit(x, Z, c=c, **kwargs)
    stratum = 1 if "strata" in kwargs else None
    events = model._baseline_arrays(stratum)[0]
    p = np.array([0.1, 0.3, 0.5, 0.8])
    for row in Z[:3]:
        ends = model.cb(
            events, row, stratum, alpha_ci=0.1, bound_type=bound_type
        )
        want = []
        for level in 1 - p:
            into = [t for t, sf in zip(events, ends[:, 0]) if sf <= level]
            out_of = [t for t, sf in zip(events, ends[:, 1]) if sf < level]
            want.append(
                [min(into, default=np.nan), min(out_of, default=np.nan)]
            )
        got = model.quantile_cb(
            p, row, stratum, alpha_ci=0.1, bound_type=bound_type
        )
        np.testing.assert_array_equal(got, want)
        q = model.qf(p, row, stratum)
        assert np.all((got[:, 0] <= q) | np.isnan(q))
        assert np.all((got[:, 1] >= q) | np.isnan(got[:, 1]))
        lower = model.quantile_cb(
            p, row, stratum, alpha_ci=0.05, bound="lower",
            bound_type=bound_type,
        )  # fmt: skip
        np.testing.assert_array_equal(lower, got[:, 0])


def test_quantiles_pair_with_their_rows(rossi):
    x, Z, c = rossi
    model = sp.CoxPH.fit(x, Z, c=c)
    rows = np.array([[0.0, 20.0], [1.0, 40.0], [0.0, 20.0]])
    p = [0.1, 0.05, 0.2]
    for kwargs in ({}, {"method": "bootstrap", "random_state": 2}):
        kwargs = {**kwargs, **({"n_boot": 20} if kwargs else {})}
        together = model.quantile_cb(p, rows, **kwargs)
        alone = [model.quantile_cb(q, z, **kwargs) for q, z in zip(p, rows)]
        np.testing.assert_array_equal(together, alone)
    assert np.isnan(model.quantile_cb(np.nan, rows[0])).all()
    with pytest.warns(UserWarning, match=r"\[0, 1\]"):
        assert np.isnan(model.quantile_cb(10, rows[0])).all()
    assert model.at(rows[0]).quantile_cb(0.1) == pytest.approx(
        model.quantile_cb(0.1, rows[0])
    )


def test_what_a_fit_does_not_have_is_refused(rossi):
    x, Z, c = rossi
    weighted = sp.CoxPH.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
    robust = weighted.params[1] + norm.ppf(0.975) * np.array(
        [-1, 1]
    ) * np.sqrt(weighted.covariance()[1, 1])
    assert weighted.param_cb("coef_1") == pytest.approx(robust)
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="method='wald'"):
            weighted.param_cb("coef_1", method=method)
    penalised = sp.CoxPH.fit(x, Z, c=c, penalizer=0.1)
    with pytest.raises(ValueError, match="penalty"):
        penalised.param_cb("coef_1")
    model = sp.CoxPH.fit(x, Z, c=c)
    restored = type(model).from_dict(model.to_dict())
    assert restored.param_cb("coef_1") == pytest.approx(
        model.param_cb("coef_1")
    )
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="refit the model to its data"):
            restored.param_cb("coef_1", method=method)
    with pytest.raises(ValueError, match="Unknown parameter 'age'"):
        model.param_cb("age")
    with pytest.raises(ValueError, match="no likelihood of its own"):
        model.quantile_cb(0.1, Z[0], method="lr")


def test_an_aliased_coefficient_has_no_bound_and_the_others_do(rossi):
    x, Z, c = rossi
    twice = np.column_stack([Z, 2 * Z[:, 0]])
    model = sp.CoxPH.fit(x, twice, c=c)
    lost = f"coef_{int(np.flatnonzero(np.isnan(model.params))[0])}"
    want = sp.CoxPH.fit(x, Z, c=c).param_cb("coef_1", method="lr")
    for method in ("wald", "lr", "bootstrap", "bca"):
        with pytest.warns(UserWarning, match="aliased"):
            assert np.isnan(model.param_cb(lost, method=method)).all()
    assert model.param_cb("coef_1", method="lr") == pytest.approx(want)


def test_time_varying_covariates_have_the_bounds_too():
    # Two of the three units change their covariate part way
    i = [1, 1, 2, 2, 3, 4, 5, 6, 6]
    tl = [0, 3, 0, 2, 0, 0, 0, 0, 4]
    x = [3, 8, 2, 5, 6, 4, 9, 4, 7]
    c = [1, 0, 1, 0, 0, 0, 1, 1, 0]
    Z = [0, 1, 0, 1, 0, 1, 0, 1, 0]
    model = sp.CoxPH.fit_tvc(i, tl, x, c, Z)
    neg_ll = model.neg_ll_of
    got = model.param_cb("coef_0", method="lr")
    crit = chi2.ppf(0.95, 1)

    def off(b):
        return 2 * (neg_ll(np.array([b])) - model.neg_ll()) - crit

    want = [
        brentq(off, model.params[0] - 20, model.params[0]),
        brentq(off, model.params[0], model.params[0] + 20),
    ]
    assert got == pytest.approx(want, abs=1e-7)
    assert model.param_cb(
        "coef_0", method="bootstrap", n_boot=30, random_state=1
    ).shape == (2,)


def test_a_model_pickles_with_its_searches_and_refits(rossi):
    x, Z, c = rossi
    model = sp.CoxPH.fit(x, Z, c=c)
    kwargs = {"method": "bca", "n_boot": 20, "random_state": 1}
    want = [
        model.param_cb("coef_1", method="lr"),
        model.param_cb("coef_1", **kwargs),
    ]
    back = pickle.loads(pickle.dumps(model))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(
            [
                back.param_cb("coef_1", method="lr"),
                back.param_cb("coef_1", **kwargs),
            ],
            want,
            rtol=1e-9,
        )
