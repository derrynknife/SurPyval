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

    from surpyval.univariate.binomial_regression import _log_likelihood
    from surpyval.univariate.discrete_time_regression import _held

    m = DiscreteTimeRegression.fit(X, Z, C, baseline="log")
    d, curve = m._design, m._curve
    zs = m._design.scaled(Z[5])

    def g(b):
        return curve.log_H(4.0, zs, b)

    lo, hi = np.log(m.cb(4.0, Z[5], on="Hf", method="lr"))
    crit = stats.norm.ppf(0.975) ** 2
    for t in (lo, hi):
        b, ll = _held(d.y, d.m, d.X, m.link, g, t, m._bs)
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
    failure). (cb's other warning is tested below.)"""
    m = DiscreteTimeRegression.fit(X, Z, C)
    kw = {"method": "bootstrap", "n_boot": 30, "random_state": 4}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a = m.cb(3, Z[0], **kw)
        b = m.cb(3, Z[0], **kw)
        pc = m.param_cb("coef_0", **kw)
    assert_allclose(a, b)
    said = [str(w.message) for w in caught if "refits" in str(w.message)]
    assert len(said) == 3 and len(set(said)) == 1
    assert said[0].startswith("4 of the 30 bootstrap refits did not reach")
    assert "4 with no finite maximum, kept" in said[0]
    assert a[0] <= m.sf(3, Z[0]) <= a[1]
    assert pc[0] < m.beta[0] < pc[1]
    with pytest.raises(ValueError, match="n_boot"):
        m.cb(3, Z[0], method="bootstrap", n_boot=1)


def _said(call):
    """What ``call()`` gives, and its warnings that a curve's bootstrap
    bounds are approximate."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = call()
    return got, [w for w in caught if "are approximate" in str(w.message)]


def test_bootstrap_bounds_on_a_curve_warn_that_they_are_approximate():
    """Each refit's curve is read at covariates scaled as the original fit
    scaled them: every bootstrap ``cb`` says so once, however many counts
    it is asked for, and names the methods that do not do it."""
    m = DiscreteTimeRegression.fit(X, Z, C)
    kw = {"n_boot": 20, "random_state": 4}
    for on in ("sf", "ff", "Hf", "hf"):
        for bound in ("two-sided", "lower"):
            _, said = _said(
                lambda: m.cb(
                    [2, 3, 5],
                    Z[0],
                    on=on,
                    bound=bound,
                    method="bootstrap",
                    **kw,
                )
            )
            assert len(said) == 1, (on, bound)
            assert said[0].category is UserWarning
            assert said[0].filename == __file__
            assert "method='lr' or method='wald'" in str(said[0].message)
    # (the numbers are the refits' percentiles, as they were)
    got, _ = _said(lambda: m.cb(3, Z[0], on="Hf", method="bootstrap", **kw))
    assert_allclose(got, [0.6649208, 850.5781], rtol=1e-6)


def test_other_bounds_do_not_warn_that_they_are_approximate():
    m = DiscreteTimeRegression.fit(X, Z, C)
    kw = {"n_boot": 20, "random_state": 4}
    for call in (
        lambda: m.cb(3, Z[0]),
        lambda: m.cb(3, Z[0], method="lr"),
        lambda: m.param_cb("coef_0", method="bootstrap", **kw),
        # with no covariate there is nothing to scale
        lambda: DiscreteTimeRegression.fit(X, c=C).cb(
            3, method="bootstrap", **kw
        ),
    ):
        assert _said(call)[1] == []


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


def _refits(x, z, c, n_boot, seed):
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
                x[keep], z[keep], c[keep], n=n[keep], baseline="constant"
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
    # cb refuses it, saying why and what to use
    with pytest.raises(ValueError, match="no BCa bound: not built for cb"):
        m.cb(3, z[0], method="bca")
    with pytest.raises(ValueError, match="no exact bound"):
        m.param_cb("coef_1", method="exact")
