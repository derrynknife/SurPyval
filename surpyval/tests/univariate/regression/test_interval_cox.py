"""The semi-parametric Cox model for interval-censored data
(``IntervalCoxPH``): its likelihood, every kind of row, counts, left
truncation, refusals, inference and saving. The comparison with R's
``icenReg::ic_sp`` is in ``tests/reference/test_interval_cox.py``."""

import json
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import surpyval as sp
from surpyval import IntervalCoxPH
from surpyval.univariate.regression import IntervalCoxPHModel
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _simulated(seed=1, N=120, exact_share=0.2, tl=False):
    """Weibull PH lives (shape 1.5, scale 10, log hazard ratio 0.7 z1 -
    0.4 z2) inspected every uniform(1, 3) from uniform(0, 2): left,
    interval and right censored, some seen exactly; with ``tl`` each
    unit entered at a uniform(0, 3) time it survived to."""
    rng = np.random.default_rng(seed)
    z1 = rng.binomial(1, 0.5, N).astype(float)
    z2 = rng.normal(size=N)
    life = 10.0 * (rng.exponential(size=N) / np.exp(0.7 * z1 - 0.4 * z2)) ** (
        1 / 1.5
    )
    entry = rng.uniform(0.0, 3.0, N) if tl else np.zeros(N)
    keep = life > entry
    x = np.empty((N, 2))
    c = np.empty(N, dtype=int)
    for i in range(N):
        start = entry[i] + rng.uniform(0.0, 2.0)
        visits = np.cumsum(np.r_[start, rng.uniform(1.0, 3.0, 30)])
        visits = visits[visits <= 25.0]
        if rng.random() < exact_share and life[i] < visits[-1]:
            x[i], c[i] = life[i], 0
        elif life[i] <= visits[0]:
            x[i], c[i] = visits[0], -1
        elif life[i] > visits[-1]:
            x[i], c[i] = visits[-1], 1
        else:
            k = np.searchsorted(visits, life[i]) - 1
            x[i], c[i] = (visits[k], visits[k + 1]), 2
    Z = np.column_stack([z1, z2])
    if tl:
        return x[keep], c[keep], Z[keep], entry[keep]
    return x, c, Z


def _log_likelihood(model, x, c, Z, n=None, tl=None):
    """The log-likelihood written out from the model's own predictions:
    each row's probability of what was seen, over its survival to
    entry."""
    n = np.ones(len(c)) if n is None else np.asarray(n, float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    total = 0.0
    for i in range(len(c)):
        z = Z[i : i + 1]
        lo, hi = x[i]
        if c[i] == 0:
            # the drop at the exact time: the survival just before it
            before = model.sf(np.nextafter(lo, -np.inf), z)
            p = before - model.sf(lo, z)
        elif c[i] == 1:
            p = model.sf(lo, z)
        elif c[i] == -1:
            # before hi, and (with an entry) after the entry
            start = 1.0 if tl is None else model.sf(tl[i], z)
            p = start - model.sf(hi, z)
        else:
            p = model.sf(lo, z) - model.sf(hi, z)
        if tl is not None:
            p = p / model.sf(tl[i], z)
        total += n[i] * np.log(p)
    return float(total)


def test_the_likelihood_is_the_models_own():
    x, c, Z = _simulated()
    model = IntervalCoxPH.fit(x, Z, c=c)
    assert model.maximum == "not proven"
    assert_allclose(model.log_likelihood, _log_likelihood(model, x, c, Z))


def test_other_coefficients_with_their_best_baseline_are_worse():
    x, c, Z = _simulated(2)
    model = IntervalCoxPH.fit(x, Z, c=c)
    best = _log_likelihood(model, x, c, Z)
    for step in ([0.05, 0.0], [0.0, -0.05], [-0.05, 0.05]):
        other = model.with_params(model.beta + np.array(step))
        assert _log_likelihood(other, x, c, Z) < best


def test_the_coefficients_are_near_the_truth_on_a_large_sample():
    x, c, Z = _simulated(3, N=2000)
    model = IntervalCoxPH.fit(x, Z, c=c)
    se = model.standard_errors()
    assert np.all(np.abs(model.beta - [0.7, -0.4]) < 4 * se)


def test_counts_are_repetition_and_order_does_not_matter():
    x, c, Z = _simulated(4, N=60)
    n = np.where(np.arange(60) % 3 == 0, 2, 1)
    with_counts = IntervalCoxPH.fit(x, Z, c=c, n=n)
    rep = np.repeat(np.arange(60), n)
    repeated = IntervalCoxPH.fit(x[rep], Z[rep], c=c[rep])
    assert_allclose(with_counts.beta, repeated.beta, rtol=1e-9)
    assert_allclose(with_counts.log_likelihood, repeated.log_likelihood)
    order = np.random.default_rng(0).permutation(60)
    shuffled = IntervalCoxPH.fit(x[order], Z[order], c=c[order], n=n[order])
    assert_allclose(shuffled.beta, with_counts.beta, rtol=1e-12)


def test_a_vacuous_entry_time_changes_nothing():
    x, c, Z = _simulated(5, N=80)
    plain = IntervalCoxPH.fit(x, Z, c=c)
    entered = IntervalCoxPH.fit(x, Z, c=c, tl=np.full(80, -1.0))
    assert_allclose(entered.beta, plain.beta, atol=1e-7)
    assert_allclose(entered.log_likelihood, plain.log_likelihood, atol=1e-8)


def test_left_truncation_is_conditional_on_survival_to_entry():
    x, c, Z, tl = _simulated(6, N=150, tl=True)
    model = IntervalCoxPH.fit(x, Z, c=c, tl=tl)
    assert model.maximum == "not proven"
    best = _log_likelihood(model, x, c, Z, tl=tl)
    assert_allclose(model.log_likelihood, best)
    for step in ([0.05, 0.0], [0.0, 0.05]):
        other = model.with_params(model.beta + np.array(step))
        assert _log_likelihood(other, x, c, Z, tl=tl) < best


def test_exact_and_right_censored_data_are_close_to_coxph():
    """Without interval rows the model is the grouped-data PH model:
    close to Cox's partial likelihood, and closer with more data."""
    rng = np.random.default_rng(7)
    z = rng.normal(size=(800, 1))
    t = rng.exponential(np.exp(-0.5 * z[:, 0]))
    cens = rng.exponential(1.5, 800)
    x, c = np.minimum(t, cens), (cens < t).astype(int)
    ours = IntervalCoxPH.fit(x, z, c=c)
    cox = sp.CoxPH.fit(x, z, c=c)
    assert abs(ours.beta[0] - cox.beta[0]) < 0.2 * cox.standard_errors()[0]
    assert ours.beta[0] != cox.beta[0]


def test_predictions_and_their_identities():
    x, c, Z = _simulated(8, N=80)
    model = IntervalCoxPH.fit(x, Z, c=c)
    t = np.array([0.5, 3.0, 7.0, 12.0, 40.0])
    rows = np.repeat([[1.0, 0.3]], t.size, 0)
    sf = model.sf(t, rows)
    assert_allclose(sf + model.ff(t, rows), 1.0)
    with np.errstate(divide="ignore"):
        assert_allclose(model.Hf(t, rows), -np.log(sf))
    assert np.all(np.diff(sf) <= 0)
    assert sf[0] == 1.0 or sf[0] <= 1.0
    # S(x | z) = S0(x) ** exp(beta'z)
    s0 = model.sf(t, np.zeros((t.size, 2)))
    assert_allclose(sf, s0 ** np.exp(model.beta @ [1.0, 0.3]))
    assert_allclose(s0, model.baseline_sf(t))
    # The masses on the Turnbull intervals sum to 1
    assert_allclose(model.p0.sum(), 1.0)


def test_center_moves_only_the_baseline():
    x, c, Z = _simulated(9, N=60)
    Z = Z + [0.0, 50.0]
    plain = IntervalCoxPH.fit(x, Z, c=c)
    centred = IntervalCoxPH.fit(x, Z, c=c, center=True)
    assert_allclose(plain.beta, centred.beta)
    q = np.array([[1.0, 50.5], [0.0, 49.0]])
    assert_allclose(plain.sf([5.0, 9.0], q), centred.sf([5.0, 9.0], q))


def test_dataframe_with_interval_columns():
    import pandas as pd

    x, c, Z = _simulated(10, N=60)
    x2 = np.column_stack([x[:, 0], x[:, 1]])
    df = pd.DataFrame(
        {
            "lo": np.where(c == -1, 0.0, x2[:, 0]),
            "hi": np.where(c == 1, np.inf, x2[:, 1]),
            "z1": Z[:, 0],
            "z2": Z[:, 1],
        }
    )
    model = IntervalCoxPH.fit_from_df(
        df, xl_col="lo", xr_col="hi", Z_cols=["z1", "z2"]
    )
    direct = IntervalCoxPH.fit(x, Z, c=c)
    assert_allclose(model.beta, direct.beta, rtol=1e-9)
    assert model.parameter_names == ["z1", "z2"]
    with pytest.raises(ValueError, match="xr_col"):
        IntervalCoxPH.fit_from_df(df, xl_col="lo", Z_cols=["z1"])


def test_refusals_say_what_to_do():
    x, c, Z = _simulated(11, N=40)
    with pytest.raises(ValueError, match="WeibullPH"):
        IntervalCoxPH.fit(x, Z, c=c, tl=np.column_stack([np.zeros(40)] * 2))
    with pytest.raises(ValueError, match="right censored"):
        IntervalCoxPH.fit(x[:, 0], Z, c=np.ones(40))
    model = IntervalCoxPH.fit(x, Z, c=c)
    # (the curves' Wald bound is refused, naming the bootstrap and
    # param_cb, #1825)
    with pytest.raises(ValueError, match="param_cb"):
        model.cb(5.0, [[0.0, 0.0]], method="wald")
    with pytest.raises(ValueError, match="method"):
        model.covariance(method="sandwich")


def test_a_separating_covariate_has_no_finite_maximum():
    x, c, Z = _simulated(12, N=60)
    late = Z[:, 0] == 1.0
    x = np.where(late[:, None], x + 100.0, x)
    with pytest.raises(NoFiniteMaximumError, match="column 0 of Z runs off"):
        IntervalCoxPH.fit(x, Z, c=c)
    with pytest.warns(UserWarning, match="No finite maximum"), fit_anyway():
        model = IntervalCoxPH.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"


def test_bounds_by_every_method():
    x, c, Z = _simulated(13, N=100)
    model = IntervalCoxPH.fit(x, Z, c=c)
    wald = model.param_cb("coef_0")
    lr = model.param_cb("coef_0", method="lr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boot = model.param_cb(
            "coef_0", method="bootstrap", n_boot=50, random_state=3
        )
        again = model.param_cb(
            "coef_0", method="bootstrap", n_boot=50, random_state=3
        )
    for lo, hi in (wald, lr, boot):
        assert lo < model.beta[0] < hi
    assert_allclose(boot, again)
    # The Wald interval is the profile standard error's
    se = model.standard_errors()[0]
    assert_allclose(wald, model.beta[0] + np.array([-1, 1]) * 1.959964 * se)


def test_saving_and_loading():
    x, c, Z = _simulated(14, N=60)
    model = IntervalCoxPH.fit(x, Z, c=c)
    text = json.dumps(model.to_dict(), allow_nan=False)
    restored = IntervalCoxPHModel.from_dict(json.loads(text))
    t = np.array([1.0, 5.0, 30.0])
    rows = np.zeros((3, 2))
    assert_allclose(restored.sf(t, rows), model.sf(t, rows))
    assert_allclose(restored.standard_errors(), model.standard_errors())
    assert restored.maximum == model.maximum
    with pytest.raises(ValueError, match="computed from the data"):
        restored.param_cb("coef_0", method="lr")


def test_diagnose_refuses_with_what_to_use():
    x, c, Z = _simulated(15, N=40)
    model = IntervalCoxPH.fit(x, Z, c=c)
    with pytest.raises(NotImplementedError, match="WeibullPH"):
        model.diagnose()


def _issue_1626_data():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(50, 1))
    x = rng.weibull(1.5, 50) * 10 * np.exp(-0.5 * Z[:, 0])
    return x, Z


def test_issue_1626_hf_is_zero_after_a_last_failure():
    # The data end with a failure: the baseline survival falls to 0 at
    # the last time, so H0 is inf there and hf, its jump, is inf. After
    # it Hf is flat (inf) and hf was the inf held for ever; it is 0.
    x, Z = _issue_1626_data()
    m = IntervalCoxPH.fit(x, Z)
    last = x.max()
    assert m.hf(last, [0.0]) == np.inf
    after = [np.nextafter(last, np.inf), last + 1, 100.0]
    np.testing.assert_array_equal(m.hf(after, [0.0]), 0.0)
    np.testing.assert_array_equal(m.df(after, [0.0]), 0.0)
    rows = [[0.0], [1.0]]
    np.testing.assert_array_equal(m.hf(after, rows, grid=True), 0.0)
    assert np.isnan(m.hf(np.nan, [0.0]))
    # The mass at the last time is what survives to it.
    assert m.df(last, [0.0]) == pytest.approx(m.sf(m.x[-2], [0.0]))


def test_issue_1626_hf_is_zero_after_a_last_censoring():
    # Intervals, the last rows right-censored at 12: hf held the jump at
    # 12 after it; at 12 it is still that jump.
    x, Z = _issue_1626_data()
    left = np.floor(x)
    X = np.c_[left, left + 1]
    c = np.full(x.size, 2)
    X[x > 12], c[x > 12] = 12, 1
    m = IntervalCoxPH.fit(X, Z, c=c)
    H = m.Hf([m.x[-2], 12.0], [0.0])
    assert m.hf(12.0, [0.0]) == pytest.approx(H[1] - H[0])
    assert m.hf(12.0, [0.0]) > 0
    np.testing.assert_array_equal(m.hf([13.0, 1e3], [0.0]), 0.0)
    np.testing.assert_array_equal(m.df([13.0, 1e3], [0.0]), 0.0)


# -- cb(method=...) (#1825) --------------------------------------------------


def test_1825_cb_bootstrap_is_the_hand_refits():
    # The units drawn as param_cb's bootstrap draws them (one multinomial
    # draw of the rows' counts), each resample refitted by the public fit.
    from surpyval.utils.linalg import bootstrap_quantile

    x, c, Z = _simulated(21, N=80)
    model = IntervalCoxPH.fit(x, Z, c=c)
    data = model._fit_data
    rs = model._resampling(lambda sample: sample, "")
    rng = np.random.default_rng(4)
    t = np.array([2.0, 5.0, 9.0])
    draws = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(20):
            counts = rs.draw(rng).counts
            keep = counts > 0
            xl = np.where(np.isinf(data.xl), data.xr, data.xl)[keep]
            xr = np.where(np.isinf(data.xr), data.xl, data.xr)[keep]
            fit = IntervalCoxPH.fit(
                np.column_stack([xl, xr]),
                data.Z[keep],
                c=data.c[keep],
                n=counts[keep],
            )
            draws.append(fit.sf(t, [1.0, 0.0]))
    draws = np.asarray(draws)
    expected = np.stack(
        [bootstrap_quantile(draws, 0.025), bootstrap_quantile(draws, 0.975)],
        axis=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cb(t, [1.0, 0.0], n_boot=20, random_state=4)
    assert_allclose(got, expected, rtol=1e-8)


def test_1825_cb_bootstrap_properties():
    x, c, Z = _simulated(22, N=100)
    model = IntervalCoxPH.fit(x, Z, c=c)
    t = np.array([3.0, 6.0, 10.0])
    z = [[0.0, 0.0], [1.0, 0.5], [0.0, -1.0]]
    boot = dict(n_boot=100, random_state=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = model.cb(t, z, **boot)
        # the default is the bootstrap, the one kind offered
        np.testing.assert_array_equal(
            two, model.cb(t, z, method="bootstrap", **boot)
        )
        for on in ("sf", "ff", "Hf"):
            point = getattr(model, on)(t, z)
            bounds = model.cb(t, z, on=on, **boot)
            assert np.all((bounds[:, 0] <= point) & (point <= bounds[:, 1]))
            assert bounds.shape == (3, 2)
            for side in ("lower", "upper"):
                assert model.cb(t, z, on=on, bound=side, **boot).shape == (3,)
        assert model.cb(4.0, [0.0, 0.0], **boot).shape == (2,)
        wide = model.cb(t, z, alpha_ci=0.1, **boot)
        np.testing.assert_array_equal(
            model.cb(t, z, bound="lower", **boot), wide[:, 0]
        )
        np.testing.assert_array_equal(
            model.cb(t, z, bound="upper", **boot), wide[:, 1]
        )
    for bad in (1, 2.5, True):
        with pytest.raises(ValueError, match="'n_boot' must be"):
            model.cb(t, z, n_boot=bad)


def test_1825_cb_refusals():
    x, c, Z = _simulated(11, N=40)
    model = IntervalCoxPH.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="Huang 1996") as error:
        model.cb(5.0, [0.0, 0.0], method="wald")
    assert "IntervalCoxPH.cb" in str(error.value)
    assert "Use method='bootstrap'" in str(error.value)
    with pytest.raises(ValueError, match="Banerjee 2007") as error:
        model.cb(5.0, [0.0, 0.0], method="lr")
    assert "Use method='bootstrap'" in str(error.value)
    # current-status rows (each unit seen once: failed before, or alive
    # at, one inspection): the limit is only conjectured (Banerjee 2007,
    # section 4)
    alive = c == 1
    # (one unit alone was seen alive, with the lowest first covariate of
    # those that had failed by then: a coefficient runs off)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        current = IntervalCoxPH.fit(
            np.where(alive, x[:, 0], x[:, 1]), Z, c=np.where(alive, 1, -1)
        )
    with pytest.raises(ValueError, match="current-status") as error:
        current.cb(5.0, [0.0, 0.0], method="lr")
    assert "Use method='bootstrap'" in str(error.value)


def test_1825_cb_method_contract():
    from surpyval.tests.conformance.test_options import (
        method_contract_problems,
    )

    x, c, Z = _simulated(11, N=40)
    model = IntervalCoxPH.fit(x, Z, c=c)

    def call(how):
        kw = {} if how is None else {"method": how}
        kw.update(n_boot=5, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.cb(5.0, [0.0, 0.0], **kw)

    assert method_contract_problems(call, {"bootstrap"}, set()) == []


def _aliased_fixture():
    """The conformance registry's IntervalCoxPH fixture, as registered
    and with its last column repeated (aliased)."""
    from surpyval.tests.conformance.registry import CASES

    case = next(c for c in CASES if c.name == "IntervalCoxPH")
    data = case.data()
    Z = np.asarray(data["Z"], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = case.fit(data)
        aliased = case.fit({**data, "Z": np.c_[Z, Z[:, -1]]})
    return plain, aliased


def test_1959_bootstrap_refits_drop_the_columns_the_fit_dropped():
    plain, model = _aliased_fixture()
    np.testing.assert_array_equal(model.aliased, [2])
    boot = dict(method="bootstrap", n_boot=20, random_state=0)
    for name in ("coef_0", "coef_1"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # (so few refits warn that they are few)
            warnings.filterwarnings("ignore", message=".*refits are few")
            got = model.param_cb(name, **boot)
        # the repeated column changes nothing in the refits of the others
        np.testing.assert_array_equal(got, plain.param_cb(name, **boot))
        assert np.all(np.isfinite(got))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        se = model.standard_errors("bootstrap", n_boot=20, random_state=0)
    np.testing.assert_array_equal(
        se[:2], plain.standard_errors("bootstrap", n_boot=20, random_state=0)
    )
    assert np.isnan(se[2])
    # the aliased coefficient keeps its own bound: nan, one warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model.param_cb("coef_2", **boot)
    assert np.all(np.isnan(out))
    assert len(caught) == 1
    assert "'coef_2' was not estimated" in str(caught[0].message)
    assert "aliased" in str(caught[0].message)


def test_1959_a_resample_that_aliases_an_estimated_column_fails():
    # z3 is non-zero on two units only: a resample that draws neither
    # leaves it constant, so the coefficient the fit estimated cannot be
    # estimated there; that refit fails and is counted. The last column
    # repeats z1, aliased in the fit itself.
    x, c, Z = _simulated(21, N=40)
    z3 = np.zeros(len(c))
    z3[[3, 7]] = [1.0, 2.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = IntervalCoxPH.fit(x, np.c_[Z, z3, Z[:, 0]], c=c)
    assert model.maximum == "not proven"
    np.testing.assert_array_equal(model.aliased, [3])
    n_boot, seed = 40, 6
    rs = model._resampling(lambda sample: sample, "")
    rows = model._fit_data.Z[:, 2] != 0
    rng = np.random.default_rng(seed)
    missed = np.array(
        [np.all(rs.draw(rng).counts[rows] == 0) for _ in range(n_boot)]
    )
    assert 0 < missed.sum() < n_boot
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        draws = model._bootstrap(n_boot, seed)
        model.param_cb(
            "coef_0", method="bootstrap", n_boot=n_boot, random_state=seed
        )
    np.testing.assert_array_equal(np.isnan(draws[:, 0]), missed)
    assert np.all(np.isnan(draws[:, 3]))
    text = " ".join(str(w.message) for w in caught)
    assert (
        "{} raised ValueError: a coefficient is aliased in the "
        "resample".format(missed.sum())
    ) in text
