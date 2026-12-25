"""DiscreteTimeRegression: lives in whole counts with covariates on the
hazard per count.

The principles that apply beyond the conformance battery: the closed
forms it reduces to (Kaplan-Meier, the geometric fit and its hazard
ratio), delayed entry as person-period rows, every refusal, the
likelihood-ratio bound on log H against the exact profile of a linear
predictor where they coincide, the bootstrap's seeds and warnings, and
saving. R's ``glm`` on person-period rows is in
``tests/reference/test_discrete_time_regression.py``.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import surpyval as sp
from surpyval import DiscreteTimeRegression

X = np.array([3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6, 3, 2])
C = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0])
Z = np.column_stack(
    [
        [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
        np.linspace(-1.0, 1.0, 16).round(3),
    ]
)
LINKS = ("cloglog", "logit", "probit")
BASELINES = ("free", "constant", "log")


@pytest.fixture(
    params=[(link, b) for link in LINKS for b in BASELINES],
    ids=lambda p: f"{p[0]}-{p[1]}",
)
def model(request):
    link, baseline = request.param
    return DiscreteTimeRegression.fit(X, Z, C, link=link, baseline=baseline)


# -- what it reduces to ------------------------------------------------------


def test_constant_baseline_alone_is_the_geometric_fit():
    for link in LINKS:
        m = DiscreteTimeRegression.fit(X, c=C, link=link, baseline="constant")
        # the geometric MLE: failures over the counts at risk
        p = (C == 0).sum() / X.sum()
        assert_allclose(m.hf(1.0), p, rtol=1e-12)
        assert_allclose(sp.Geometric.fit(X, C).params[0], p, rtol=1e-6)
        k = np.arange(1.0, 10.0)
        assert_allclose(m.sf(k), (1 - p) ** k, rtol=1e-12)


def test_cloglog_coefficient_is_a_geometric_hazard_ratio():
    m = DiscreteTimeRegression.fit(X, Z[:, :1], C, baseline="constant")
    p0 = m.hf(1.0, [0.0])
    hr = np.exp(m.beta[0])
    k = np.arange(1.0, 8.0)
    # 1 - h = (1 - h0) ** hr: a discrete model's hr=
    assert_allclose(m.sf(k, [1.0]), (1 - p0) ** (hr * k), rtol=1e-12)
    assert_allclose(m.hf(1.0, [1.0]), 1 - (1 - p0) ** hr, rtol=1e-12)


def test_free_baseline_alone_is_kaplan_meier_with_delayed_entry():
    tl = np.where(np.arange(X.size) % 4 == 0, np.minimum(1, X - 1), 0)
    m = DiscreteTimeRegression.fit(X, c=C, tl=tl)
    km = sp.KaplanMeier.fit(X, C, tl=tl)
    k = np.arange(1.0, 10.0)
    assert_allclose(m.sf(k), km.sf(k), rtol=1e-12)


def test_delayed_entry_is_the_rows_from_entry():
    """A unit entered after ``tl`` counts is the same likelihood as the
    rows ``tl + 1 .. x`` of a unit entered at 0, which a unit censored at
    ``tl`` and failing later does not change: checked by the person-period
    likelihood written out."""
    tl = np.array([0, 2, 0, 3, 1, 0, 0, 2, 0, 4, 0, 0, 2, 0, 1, 0])
    m = DiscreteTimeRegression.fit(X, Z, C, tl=tl, baseline="log")
    ll = 0.0
    for x, c, t, z in zip(X, C, tl, Z):
        for k in range(t + 1, x + 1):
            h = m.hf(float(k), z)
            ll += np.log(h) if (c == 0 and k == x) else np.log1p(-h)
    assert_allclose(m.log_likelihood, ll, rtol=1e-12)


# -- data handling (principles 3, 5, 6) --------------------------------------


def test_counts_are_repeated_rows(model):
    n = np.ones(X.size)
    n[[0, 4]] = [2, 3]
    with_n = DiscreteTimeRegression.fit(
        X, Z, C, n, link=model.link, baseline=model.baseline
    )
    rep = np.repeat(np.arange(X.size), n.astype(int))
    repeated = DiscreteTimeRegression.fit(
        X[rep], Z[rep], C[rep], link=model.link, baseline=model.baseline
    )
    assert_allclose(with_n.params, repeated.params, rtol=1e-10)
    assert_allclose(with_n.log_likelihood, repeated.log_likelihood)
    assert_allclose(with_n.covariance(), repeated.covariance(), rtol=1e-8)


def test_covariate_units_and_origin(model):
    moved = Z * [1.0, 1000.0] + [5.0, -40.0]
    again = DiscreteTimeRegression.fit(
        X, moved, C, link=model.link, baseline=model.baseline
    )
    assert_allclose(again.beta, model.beta / [1.0, 1000.0], rtol=1e-8)
    q = Z[:4] * [1.0, 1000.0] + [5.0, -40.0]
    assert_allclose(
        again.sf([2, 3, 4, 6], q), model.sf([2, 3, 4, 6], Z[:4]), rtol=1e-8
    )
    assert_allclose(again.log_likelihood, model.log_likelihood, rtol=1e-12)


def test_missing_covariate_drops_its_row_with_one_warning():
    Zm = Z.copy()
    Zm[3, 1] = np.nan
    with pytest.warns(UserWarning, match="Dropped 1 of 16 rows"):
        m = DiscreteTimeRegression.fit(X, Zm, C)
    keep = np.arange(X.size) != 3
    plain = DiscreteTimeRegression.fit(X[keep], Z[keep], C[keep])
    assert_allclose(m.params, plain.params)
    assert np.isnan(m.sf([2.0, 3.0], [[1.0, np.nan], [0.0, 0.1]])[0])


def test_aliased_column():
    Zd = np.column_stack([Z, 2.0 * Z[:, 1]])
    with pytest.warns(UserWarning, match=r"column\(s\) 2 of Z"):
        m = DiscreteTimeRegression.fit(X, Zd, C)
    plain = DiscreteTimeRegression.fit(X, Z, C)
    assert np.isnan(m.beta[2]) and list(m.aliased) == [2]
    assert_allclose(m.params[:-1], plain.params, rtol=1e-10)
    with pytest.warns(UserWarning, match="was not estimated"):
        assert np.all(np.isnan(m.param_cb("coef_2")))


# -- refusals (principle 2) ---------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"c": np.where(C == 1, 2, 0)}, "interval-censored"),
        ({"c": np.where(C == 1, -1, 0)}, "IntervalCoxPH"),
        ({"tr": 10.0}, "Right truncation"),
        ({"x": X + 0.5}, "whole, finite counts"),
        ({"x": np.where(np.arange(16) == 0, 0, X)}, "count 1 or later"),
        ({"tl": X}, "x > tl"),
        ({"link": "log"}, "link must be one of"),
        ({"baseline": "spline"}, "baseline must be one of"),
        ({"x": np.where(np.arange(16) == 0, np.nan, X)}, "missing value"),
    ],
)
def test_refusals_name_the_fix(kwargs, match):
    args = {"x": X, "Z": Z, "c": C, **kwargs}
    with pytest.raises(ValueError, match=match):
        DiscreteTimeRegression.fit(**args)


def test_no_failures_names_the_exact_bound():
    with pytest.raises(ValueError, match="Bernoulli.fit"):
        DiscreteTimeRegression.fit(X, Z, np.ones(X.size))


def test_separation_is_refused():
    # every unit with z0 = 1 survives: that level has no failure
    c = np.where(Z[:, 0] == 1, 1, C)
    with pytest.raises(ValueError, match="no finite maximum"):
        DiscreteTimeRegression.fit(X, Z, c)


def test_on_df_is_refused_naming_hf_and_sf(model):
    with pytest.raises(ValueError, match="on='hf' and on='sf'"):
        model.cb(3, Z[0], on="df")


# -- predictions -------------------------------------------------------------


def test_off_the_counts(model):
    z = Z[0]
    assert model.sf(3.5, z) == model.sf(3.0, z)
    assert model.hf(3.5, z) == 0.0 and model.df(3.5, z) == 0.0
    assert model.sf(0.0, z) == 1.0 and model.hf(0.0, z) == 0.0
    assert_allclose(
        model.df([2.0, 3.0], z),
        model.hf([2.0, 3.0], z) * model.sf([1.0, 2.0], z),
        rtol=1e-12,
    )


def test_free_baseline_fixed_hazards():
    # nothing fails on count 6 but a unit at risk: hazard 0; the free
    # baseline holds past the last count at risk
    m = DiscreteTimeRegression.fit(X, Z, C)
    assert m.alpha[7] == -np.inf and m.hf(8.0, Z[0]) == 0.0
    assert m.sf(20.0, Z[0]) == m.sf(m.alpha.size, Z[0])
    for method in ("wald", "lr"):
        assert_allclose(m.cb(8.0, Z[0], on="hf", method=method), [0, 0])
        assert_allclose(m.cb(1.0, Z[0], on="sf", method=method)[0] <= 1, 1)
    # nothing at risk fails before count 1
    assert_allclose(m.cb(0.0, Z[0], method="wald"), [1.0, 1.0])


def test_shapes(model):
    assert np.ndim(model.sf(3, Z[0])) == 0
    assert model.sf([1, 2, 3], Z[0]).shape == (3,)
    assert model.sf(3, Z[:4]).shape == (4,)
    assert model.cb([1, 2, 3], Z[:3]).shape == (3, 2)
    assert model.cb(3, Z[0]).shape == (2,)
    assert np.ndim(model.cb(3, Z[0], bound="lower")) == 0


# -- bounds ------------------------------------------------------------------


def test_lr_bound_on_log_H_is_the_linear_profile_where_they_agree():
    """With a constant baseline ``log H(k | z) = log k + log(-log(1 -
    h(eta)))`` is increasing in the one linear predictor ``eta``, so the
    likelihood held at ``log H`` (sequential quadratic programming) and
    at ``eta`` (the binomial engine's exact linear profile) give the same
    bounds."""
    for link in LINKS:
        m = DiscreteTimeRegression.fit(X, Z, C, link=link, baseline="constant")
        for k in (1.0, 4.0):
            sf = m.cb(k, Z[2], method="lr")
            hf = m.cb(k, Z[2], on="hf", method="lr")
            assert_allclose(sf, (1 - hf[::-1]) ** k, rtol=1e-8)


def test_lr_bound_holds_the_deviance_at_its_critical_value():
    from scipy import stats

    from surpyval.univariate.binomial_regression import (
        _log_likelihood,
        score_and_information,
    )
    from surpyval.univariate.discrete_time_regression import _held

    m = DiscreteTimeRegression.fit(X, Z, C, baseline="log")
    d, curve = m._design, m._curve
    zs = m._design.scaled(Z[5])

    def g(b):
        return curve.log_H(4.0, zs, b)

    lo, hi = np.log(m.cb(4.0, Z[5], on="Hf", method="lr"))
    crit = stats.norm.ppf(0.975) ** 2
    for t in (lo, hi):
        b, ll = _held(
            lambda b: _log_likelihood(d.y, d.m, m.link, d.X @ b),
            lambda b: score_and_information(d.y, d.m, d.X, m.link, d.X @ b),
            g,
            t,
            m._bs,
        )
        assert abs(g(b)[0] - t) < 1e-10
        assert_allclose(2 * (m.log_likelihood - ll), crit, rtol=1e-7)
        assert ll == _log_likelihood(d.y, d.m, m.link, d.X @ b)


def test_bounds_agree_across_targets(model):
    k, z = [2.0, 4.0], Z[[1, 6]]
    for method in ("wald", "lr"):
        sf = model.cb(k, z, method=method)
        ff = model.cb(k, z, on="ff", method=method)
        H = model.cb(k, z, on="Hf", method=method)
        assert_allclose(ff, 1 - sf[:, ::-1], rtol=1e-10)
        assert_allclose(H, -np.log(sf[:, ::-1]), rtol=1e-8)
        est = model.sf(k, z)
        assert np.all((sf[:, 0] <= est) & (est <= sf[:, 1]))
        lower = model.cb(k, z, method=method, bound="lower", alpha_ci=0.1)
        assert_allclose(
            lower, model.cb(k, z, method=method, alpha_ci=0.2)[:, 0]
        )


def test_bootstrap_is_seeded_and_counts_open_refits():
    """The same seed gives the same refits: the same bounds, and one
    warning each counting the same refits with no finite maximum (16
    units, a binary covariate: a resample can leave a level without a
    failure). (Fisher scoring stalled 4e-11 below the maximum of a fourth,
    which was counted with them.)"""
    m = DiscreteTimeRegression.fit(X, Z, C)
    kw = {"method": "bootstrap", "n_boot": 30, "random_state": 4}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a = m.cb(3, Z[0], **kw)
        b = m.cb(3, Z[0], **kw)
        pc = m.param_cb("coef_0", **kw)
    assert_allclose(a, b)
    said = [
        str(w.message) for w in caught if "did not reach" in str(w.message)
    ]
    assert len(said) == 3 and len(set(said)) == 1
    assert said[0].startswith("3 of the 30 bootstrap refits did not reach")
    assert "3 with no finite maximum, kept" in said[0]
    assert a[0] <= m.sf(3, Z[0]) <= a[1]
    assert pc[0] < m.beta[0] < pc[1]
    with pytest.raises(ValueError, match="n_boot"):
        m.cb(3, Z[0], method="bootstrap", n_boot=1)


def _uncentred(extra):
    """60 lives whose covariates are far from 0 and on unlike scales (a
    binary one, and a load of about 100), and an ``extra`` column:

    - ``"aliased"``: a multiple of the binary one, which the fit itself
      leaves out;
    - ``"constant"``: 0.1 but for three units, so constant on a resample
      without them;
    - ``"collinear"``: the binary one but for three units, so the same
      column on a resample without them."""
    rng = np.random.default_rng(3)
    binary = np.tile([0.0, 1.0], 30)
    load = rng.normal(100.0, 7.0, 60)
    p = 1.0 - np.exp(-np.exp(-1.5 + 0.6 * binary - 0.04 * (load - 100.0)))
    life = rng.geometric(p)
    cens = rng.integers(3, 9, size=60)
    x = np.minimum(life, cens).astype(float)
    c = (life > cens).astype(int)
    # (the three units fail on counts others survive, so a resample with
    # any of them determines the column's coefficient)
    three = [10, 20, 30]
    x[three], c[three] = [3.0, 4.0, 5.0], 0
    columns = [binary, load]
    if extra == "aliased":
        columns.insert(1, 2.0 * binary + 1.0)
    elif extra == "constant":
        columns.append(np.full(60, 0.1))
        columns[-1][three] = 0.3
    elif extra == "collinear":
        columns.append(binary.copy())
        columns[-1][three] = 1.0
    return x, np.column_stack(columns), c, np.where(x > 2, 1.0, 0.0)


def _log_H(m, k, z):
    return np.log(m.Hf(k, z))


def _predictor(m, k, z):
    """The linear predictor, from the public hazard (log-log link)."""
    with np.errstate(divide="ignore"):
        return np.log(-np.log1p(-m.hf(k, z)))


def _ends(values):
    """The 2.5% and 97.5% percentiles of each column (numpy's default
    rule); one at, or between a value and, a limit (a refit with no
    failure at the count has hazard 0) is that limit."""
    v = np.quantile(np.clip(values, -1e300, 1e300), [0.025, 0.975], axis=0).T
    return np.where(np.abs(v) > 1e200, np.copysign(np.inf, v), v)


@pytest.mark.filterwarnings("ignore:Covariate column")
@pytest.mark.parametrize("entry", [False, True], ids=["", "entry"])
@pytest.mark.parametrize("baseline", BASELINES)
@pytest.mark.parametrize("extra", [None, "aliased", "constant", "collinear"])
def test_issue_1894_bootstrap_cb_is_the_percentiles_of_the_public_refits(
    extra, baseline, entry
):
    """``cb(method="bootstrap")`` is the percentiles of the curves the
    public fitter gives on the same resamples (drawn here), whatever the
    covariates' centre and scale, with a column the fit leaves out, and
    with one only some resamples leave out. Each refit's curve used to be
    read at covariates scaled by the original fit's design."""
    x, z, c, tl = _uncentred(extra)
    tl = tl if entry else None
    m = DiscreteTimeRegression.fit(x, z, c, tl=tl, baseline=baseline)
    refits = _refits(x, z, c, 100, 5, baseline, tl)
    dropped = sum(r.aliased.size > m.aliased.size for r in refits)
    assert (dropped > 0) == (extra in ("constant", "collinear"))
    k, rows = np.array([2.0, 3.0, 5.0]), z[[0, 1, 20]] + 0.05
    kw = dict(method="bootstrap", n_boot=100, random_state=5)
    H = np.exp(_ends([_log_H(r, k, rows) for r in refits]))
    assert_allclose(m.cb(k, rows, on="Hf", **kw), H, rtol=1e-9)
    assert_allclose(m.cb(k, rows, **kw), np.exp(-H[:, ::-1]), rtol=1e-9)
    assert_allclose(m.cb(k, rows, on="ff", **kw), -np.expm1(-H), rtol=1e-9)
    h = -np.expm1(-np.exp(_ends([_predictor(r, k, rows) for r in refits])))
    assert_allclose(m.cb(k, rows, on="hf", **kw), h, rtol=1e-9)


@pytest.mark.filterwarnings("ignore:Covariate column")
@pytest.mark.parametrize("extra", ["aliased", "constant"])
def test_bca_cb_is_the_textbook_interval_of_the_public_refits(extra):
    """``cb(method="bca")`` is Efron's interval (_helpers.textbook_bca)
    of ``log H`` and of the linear predictor, from public fits to the
    resamples and to the data with each life left out."""
    from surpyval.tests._helpers import textbook_bca

    x, z, c, _ = _uncentred(extra)
    m = DiscreteTimeRegression.fit(x, z, c, baseline="log")
    refits = _refits(x, z, c, 200, 5, "log")
    jack = [
        DiscreteTimeRegression.fit(
            np.delete(x, i),
            np.delete(z, i, axis=0),
            np.delete(c, i),
            baseline="log",
        )
        for i in range(60)
    ]
    kw = dict(method="bca", n_boot=200, random_state=5)
    k, row = 3.0, z[20] + 0.05

    def ends(of, **how):
        return textbook_bca(
            [of(r, k, row) for r in refits],
            of(m, k, row),
            [of(r, k, row) for r in jack],
            **how,
        )

    H = np.exp(ends(_log_H))
    assert_allclose(m.cb(k, row, on="Hf", **kw), H, rtol=1e-8)
    assert_allclose(m.cb(k, row, **kw), np.exp(-H[::-1]), rtol=1e-8)
    assert_allclose(m.cb(k, row, on="ff", **kw), -np.expm1(-H), rtol=1e-8)
    h = -np.expm1(-np.exp(ends(_predictor)))
    assert_allclose(m.cb(k, row, on="hf", **kw), h, rtol=1e-8)
    for bound in ("lower", "upper"):
        one = np.exp(ends(_log_H, bound=bound))
        got = m.cb(k, row, on="Hf", bound=bound, **kw)
        assert_allclose(got, one, rtol=1e-8)


def test_bca_cb_at_a_limit():
    """The only failure at count 2: without it the hazard there is 0, so
    the acceleration is taken as 0 and the interval is the bias-corrected
    one, its lower end the refits' limit of 0. Values the data fix are
    their own bounds."""
    x = np.array([1, 1, 1, 2, 3, 3, 3, 4, 4, 5, 5, 6])
    m = DiscreteTimeRegression.fit(x)
    kw = dict(method="bca", n_boot=200, random_state=5)
    lo, hi = m.cb(2, on="hf", **kw)
    assert lo == 0.0 and m.hf(2) < hi < 1.0
    assert_allclose(m.cb(0, **kw), [1.0, 1.0], rtol=0)
    assert_allclose(m.cb(6, **kw), [0.0, 0.0], rtol=0)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_a_resample_with_no_failure_has_a_hazard_of_0(baseline, link):
    """One failure in seven: about a third of the resamples have none, and
    their hazard is 0 at every count, the limit of the likelihood. The
    bounds are read among the refits made here, 0 where none failed."""
    x = np.array([1, 2, 3, 4, 5, 6, 6])
    c = np.array([1, 0, 1, 1, 1, 1, 1])
    fit = dict(baseline=baseline, link=link)
    m = DiscreteTimeRegression.fit(x, c=c, **fit)
    rng = np.random.default_rng(1)
    hazards = []
    for _ in range(60):
        n = rng.multinomial(x.size, np.full(x.size, 1 / x.size))
        keep = n > 0
        if n[1] == 0:
            hazards.append(0.0)
            continue
        one = DiscreteTimeRegression.fit(x[keep], c=c[keep], n=n[keep], **fit)
        hazards.append(float(one.hf(2)))
    kw = dict(method="bootstrap", n_boot=60, random_state=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = m.cb(2, on="hf", **kw)
        sf = m.cb(2, on="sf", **kw)
    assert lo == 0.0 and sf[1] == 1.0
    # (read on the linear predictor, between two refits)
    below, above = np.sort(hazards)[[57, 58]]
    assert below * (1 - 1e-9) <= hi <= above * (1 + 1e-9)
    text = f"{hazards.count(0.0)} with no finite maximum, kept at the limit "
    said = [str(w.message) for w in caught]
    assert [text + "they ran to" in t for t in said] == [True, True]
    # BCa reads the same refits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = m.cb(2, on="hf", **{**kw, "method": "bca"})
    assert lo == 0.0 and m.hf(2) < hi <= max(hazards) * (1 + 1e-9)


def test_the_hazard_with_no_failure_was_0_632():
    # the reproducer: the upper end was 1 - exp(-1), a resample with no
    # failure read at every coefficient 0
    m = DiscreteTimeRegression.fit(
        [1, 2, 3, 4, 5, 6], c=[1, 0, 1, 1, 1, 1], baseline="constant"
    )
    kw = dict(method="bootstrap", n_boot=200, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = m.cb(2, on="hf", **kw)
        intercept = m.param_cb("alpha", **kw)
    assert lo == 0.0 and m.hf(2) < hi < 0.25
    assert intercept[0] == -np.inf
    assert_allclose(1.0 - np.exp(-np.exp(intercept[1])), hi)


def test_the_warning_counts_the_refits_at_the_limit_and_near_it():
    # A covariate level with one failure: a resample without it runs off
    # and is near its limit, and one with no failure at all is at it.
    x = np.array([1, 2, 3, 4, 5, 6, 3, 4, 5, 6])
    c = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1, 1])
    z = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    m = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    rng = np.random.default_rng(3)
    draws = rng.multinomial(10, np.full(10, 0.1), size=60)
    failed = draws[:, [0, 6]] > 0
    at = int(np.sum(~failed.any(axis=1)))
    near = int(np.sum(failed.any(axis=1) & ~failed.all(axis=1)))
    kw = dict(method="bootstrap", n_boot=60, random_state=3)
    texts = []
    for ask in (
        lambda: m.cb(2, [0], **kw),
        lambda: m.param_cb("alpha", **kw),
        lambda: m.param_cb("coef_0", **kw),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ask()
        (w,) = [w for w in caught if "did not reach" in str(w.message)]
        texts.append(str(w.message))
    both = (
        f"{at + near} with no finite maximum, {at} kept at the limit they "
        f"ran to and {near} kept at the estimate they reached"
    )
    assert at > 1 and near > 1
    assert both in texts[0] and both in texts[1]
    # (the coefficient has no value at that limit)
    assert "kept at the limit" not in texts[2]


def test_bootstrap_cb_no_longer_warns_that_it_is_approximate():
    x, z, c, _ = _uncentred(None)
    m = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for method in ("bootstrap", "bca"):
            for on in ("sf", "hf"):
                m.cb(3, z[0], on=on, method=method, random_state=5, n_boot=50)


def test_param_cb_wald_is_the_summary(model):
    table = model.summary()
    for j, name in enumerate(model.parameter_names):
        assert_allclose(
            model.param_cb(name), table.iloc[j, 4:6].to_numpy(), rtol=1e-10
        )


# -- draws and saving ---------------------------------------------------------


@pytest.mark.parametrize("baseline", BASELINES)
def test_draws_follow_the_curve(baseline):
    m = DiscreteTimeRegression.fit(X, Z, C, baseline=baseline)
    draws, rows = m.random(20000, Z[:1], random_state=11)
    assert rows.shape == (20000, 2)
    k = np.arange(1.0, 9.0)
    empirical = np.array([(draws > j).mean() for j in k])
    assert np.max(np.abs(empirical - m.sf(k, Z[0]))) < 0.015
    again = m.random(20000, Z[:1], random_state=11)[0]
    assert_allclose(draws, again)


def test_saving_and_pickling(model):
    back = sp.from_dict(model.to_dict())
    k = np.arange(0.0, 11.0)
    for f in ("sf", "ff", "Hf", "hf", "df"):
        assert_allclose(getattr(back, f)(k, Z[0]), getattr(model, f)(k, Z[0]))
    assert_allclose(
        back.cb(3, Z[0], method="lr"), model.cb(3, Z[0], method="lr")
    )
    again = pickle.loads(pickle.dumps(model))
    assert_allclose(again.sf(k, Z[1]), model.sf(k, Z[1]))


def test_fit_from_df_names_and_formula():
    df = pd.DataFrame(
        {"landings": X, "c": C, "heavy": Z[:, 0], "load": Z[:, 1]}
    )
    m = DiscreteTimeRegression.fit_from_df(
        df, x_col="landings", c_col="c", Z_cols=["heavy", "load"]
    )
    assert m.parameter_names[-2:] == ["heavy", "load"]
    f = DiscreteTimeRegression.fit_from_df(
        df, x_col="landings", c_col="c", formula="heavy + load"
    )
    assert_allclose(f.params, m.params)
    assert_allclose(
        m.sf(3, df[["heavy", "load"]].iloc[:2]), m.sf(3, Z[:2]), rtol=1e-12
    )
    with pytest.raises(ValueError, match="c_col names the column"):
        DiscreteTimeRegression.fit_from_df(df, x_col="landings", c_col="cc")


def test_issue_1602_text_counts_are_refused_naming_x():
    import surpyval as sp

    x = np.array(["a", 2.0, 4.0, 4.0, 1.0, 2.0], dtype=object)
    Z = np.linspace(-1.0, 1.0, 6)[:, None]
    with pytest.raises(ValueError, match="'x' must be numbers"):
        sp.DiscreteTimeRegression.fit(x, Z)


# -- a one-sided likelihood-ratio bound above one half (#1832) --------------

_ONE_SIDED_X = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
_ONE_SIDED_C = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
_ONE_SIDED_Z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]


@pytest.fixture(scope="module")
def one_sided_model():
    return DiscreteTimeRegression.fit(
        _ONE_SIDED_X, _ONE_SIDED_Z, _ONE_SIDED_C, baseline="constant"
    )


def _lr_bounds(model, what, alpha_ci, bound):
    if what == "param":
        return float(
            model.param_cb(
                "coef_0", alpha_ci=alpha_ci, bound=bound, method="lr"
            )
        )
    return float(
        model.cb(3, [1], on=what, alpha_ci=alpha_ci, bound=bound, method="lr")
    )


@pytest.mark.parametrize("what", ["param", "sf", "ff", "Hf", "hf"])
@pytest.mark.filterwarnings("ignore:alpha_ci is the significance level")
@pytest.mark.parametrize("alpha_ci", [0.8, 0.95])
def test_issue_1832_lr_one_sided_above_half_is_the_other_side(
    one_sided_model, what, alpha_ci
):
    # The signed root of the deviance reaches z(1 - alpha_ci), negative
    # above one half: the lower bound at 0.8 is the upper at 0.2.
    m = one_sided_model
    assert_allclose(
        _lr_bounds(m, what, alpha_ci, "lower"),
        _lr_bounds(m, what, 1 - alpha_ci, "upper"),
        rtol=1e-12,
    )
    assert_allclose(
        _lr_bounds(m, what, alpha_ci, "upper"),
        _lr_bounds(m, what, 1 - alpha_ci, "lower"),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "what, alpha_ci, expected",
    [
        # Pinned before the fix of #1832: unchanged at or below one half.
        ("param", 0.05, (0.6464722744418014, 3.0482608734372794)),
        ("param", 0.2, (1.1883200846476405, 2.391492348581418)),
        ("sf", 0.05, (0.07430798341802682, 0.517401928056739)),
        ("sf", 0.2, (0.1410804197301816, 0.37658301923224685)),
        ("hf", 0.05, (0.1971963329681271, 0.5795847202376522)),
        ("hf", 0.2, (0.27786192431565904, 0.4794182795471165)),
    ],
)
def test_issue_1832_lr_one_sided_at_or_below_half_unchanged(
    one_sided_model, what, alpha_ci, expected
):
    got = [
        _lr_bounds(one_sided_model, what, alpha_ci, b)
        for b in ("lower", "upper")
    ]
    assert_allclose(got, expected, rtol=1e-9)


# -- the BCa interval of the case bootstrap ----------------------------------


def _larger():
    """60 lives, a binary and a continuous covariate, a constant baseline:
    every resample of it has a finite maximum."""
    rng = np.random.default_rng(11)
    z = np.column_stack([np.tile([0.0, 1.0], 30), np.linspace(-1, 1, 60)])
    p = 1.0 - np.exp(-np.exp(-1.5 + 0.6 * z[:, 0] - 0.4 * z[:, 1]))
    life = rng.geometric(p)
    cens = rng.integers(3, 9, size=60)
    return np.minimum(life, cens).astype(float), z, (life > cens).astype(int)


def _refits(x, z, c, n_boot, seed, baseline="constant", tl=None):
    """The public fits to the case bootstrap's resamples, drawn here as
    the model draws them: one multinomial of the units over the rows, from
    a generator seeded ``seed``."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        n = rng.multinomial(x.size, np.full(x.size, 1 / x.size))
        keep = n > 0
        out.append(
            DiscreteTimeRegression.fit(
                x[keep],
                z[keep],
                c[keep],
                n=n[keep],
                tl=None if tl is None else tl[keep],
                baseline=baseline,
            )
        )
    return out


def test_bca_param_cb_is_the_textbook_interval_of_the_refits():
    # Efron's BCa interval (_helpers.textbook_bca), from refits to the
    # resamples drawn here and a jackknife fitted here (each life left
    # out), is param_cb(method="bca")'s, on each parameter.
    from surpyval.tests._helpers import textbook_bca

    x, z, c = _larger()
    m = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    refits = _refits(x, z, c, 200, 5)
    jack = [
        DiscreteTimeRegression.fit(
            np.delete(x, i),
            np.delete(z, i, axis=0),
            np.delete(c, i),
            baseline="constant",
        )
        for i in range(60)
    ]
    kw = dict(method="bca", n_boot=200, random_state=5)
    for j, name in enumerate(m.parameter_names):
        expected = textbook_bca(
            [r.params[j] for r in refits],
            m.params[j],
            [r.params[j] for r in jack],
        )
        assert_allclose(m.param_cb(name, **kw), expected, rtol=1e-6)


def test_bca_moves_the_interval_the_way_its_bias_goes():
    # On 60 lives coef_0's refits are skewed: 0.54 of them below the
    # estimate (z0 > 0), so BCa reads both ends at higher levels than the
    # percentile interval does, and moves the interval up (0.371 to 0.402
    # and 1.492 to 1.658: the upper more, its acceleration positive).
    x, z, c = _larger()
    m = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    draws = np.array([r.beta[0] for r in _refits(x, z, c, 200, 5)])
    assert np.mean(draws < m.beta[0]) > 0.5
    kw = dict(n_boot=200, random_state=5)
    pct = m.param_cb("coef_0", method="bootstrap", **kw)
    bca = m.param_cb("coef_0", method="bca", **kw)
    assert bca[0] > pct[0] and bca[1] > pct[1]


def test_bca_contract():
    x, z, c = _larger()
    m = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    kw = dict(method="bca", n_boot=60, random_state=7)
    two = m.param_cb("coef_1", alpha_ci=0.2, **kw)
    lower = m.param_cb("coef_1", alpha_ci=0.1, bound="lower", **kw)
    upper = m.param_cb("coef_1", alpha_ci=0.1, bound="upper", **kw)
    assert two.shape == (2,) and np.ndim(lower) == 0
    assert_allclose(two, [lower, upper], rtol=0)
    assert_allclose(two, m.param_cb("coef_1", alpha_ci=0.2, **kw), rtol=0)
    assert two[0] < m.beta[1] < two[1]
    with pytest.raises(ValueError, match="n_boot"):
        m.param_cb("coef_1", method="bca", n_boot=1)
    # and on a curve
    two = m.cb([2, 3], z[0], alpha_ci=0.2, **kw)
    lower = m.cb([2, 3], z[0], alpha_ci=0.1, bound="lower", **kw)
    upper = m.cb([2, 3], z[0], alpha_ci=0.1, bound="upper", **kw)
    assert_allclose(two, np.column_stack([lower, upper]), rtol=0)
    with pytest.raises(ValueError, match="no exact bound"):
        m.param_cb("coef_1", method="exact")


def test_the_probit_log_baseline_at_infinity():
    """``Phi(a + g log k)`` with ``g < 0`` falls faster than any power of
    ``k``, so its sum converges and the survival does not reach 0; the
    limit is not worked out (``nan``) rather than given as 0."""
    x = np.array([1] * 30 + [2] * 14 + [3] * 8 + [4] * 5 + [9] * 43)
    c = np.array([0] * 57 + [1] * 43)
    m = DiscreteTimeRegression.fit(x, c=c, link="probit", baseline="log")
    assert -1 < m.params[1] < 0
    far = m.sf([1e4, 1e5, 1e6])
    assert np.ptp(far) < 1e-3 and far[-1] > 0.1
    assert np.isnan(m.sf(np.inf))


@pytest.mark.parametrize("baseline", ["constant", "free"])
def test_covariates_that_overlap_by_a_hair_have_a_maximum(baseline):
    """Six units at one count: the third survived at a covariate above one
    that failed by 1e-9, which was refused as separated. As much below it,
    there is none."""
    x, c = np.ones(6), [1, 1, 1, 0, 0, 0]
    model = DiscreteTimeRegression.fit(
        x, [0, 1, 2 + 1e-9, 2, 3, 4], c, baseline=baseline, link="logit"
    )
    assert 5 < model.beta[0] < 40
    np.testing.assert_allclose(model.log_likelihood, -2 * np.log(2), atol=1e-4)
    for gap in (0.0, 1e-9):
        with pytest.raises(ValueError, match="covariates separate the units"):
            DiscreteTimeRegression.fit(
                x, [0, 1, 2 - gap, 2, 3, 4], c, baseline=baseline
            )
