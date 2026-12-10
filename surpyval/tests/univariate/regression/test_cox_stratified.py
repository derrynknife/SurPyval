"""Stratified Cox proportional-hazards models (#214).

Stratification fits a separate baseline hazard per stratum while sharing the
coefficient vector, summing the partial likelihood within strata. The tests
pin the three properties that make it correct:

* it recovers the true coefficient when a strong per-stratum baseline is
  *confounded* with the covariate -- the case where an ordinary Cox fit is
  badly biased;
* a single stratum reduces exactly to an ordinary Cox fit; and
* the stratified partial log-likelihood factorises into the sum of the
  per-stratum ordinary Cox log-likelihoods.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import CoxPH
from surpyval.univariate.regression.semi_parametric_regression_model import (
    SemiParametricRegressionModel,
)


def _confounded(seed, n=600, true_beta=0.8):
    """Baseline scale differs by stratum and the covariate is correlated
    with the stratum, so an unstratified fit is confounded."""
    rng = np.random.default_rng(seed)
    strat = rng.integers(0, 3, n)
    Z = rng.normal(strat.astype(float), 1.0).reshape(-1, 1)
    base_scale = np.array([1.0, 6.0, 30.0])[strat]
    lam = np.exp(true_beta * Z[:, 0]) / base_scale
    t = rng.exponential(1.0 / lam)
    cens = rng.exponential(np.median(1.0 / lam) * 2)
    x = np.minimum(t, cens)
    c = (cens < t).astype(int)
    return x, Z, c, strat


def test_stratified_recovers_beta_when_pooled_is_biased():
    true_beta = 0.8
    strat_est, pool_est = [], []
    for s in range(25):
        x, Z, c, strat = _confounded(s, true_beta=true_beta)
        strat_est.append(sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat).beta[0])
        pool_est.append(sp.CoxPH.fit(x=x, Z=Z, c=c).beta[0])
    strat_est = np.array(strat_est)
    pool_est = np.array(pool_est)
    # Stratified is close to the truth; pooled is badly biased towards zero.
    assert abs(strat_est.mean() - true_beta) < 0.1
    assert pool_est.mean() < 0.4  # confounding attenuates the pooled estimate
    # And the stratified estimator is meaningfully closer to the truth.
    assert abs(strat_est.mean() - true_beta) < abs(pool_est.mean() - true_beta)


def test_single_stratum_equals_ordinary_cox():
    rng = np.random.default_rng(1)
    n = 300
    Z = rng.normal(0, 1, (n, 2))
    lin = 0.5 * Z[:, 0] - 0.3 * Z[:, 1]
    x = rng.exponential(1 / np.exp(lin))
    c = (rng.random(n) < 0.2).astype(int)
    m_plain = sp.CoxPH.fit(x=x, Z=Z, c=c)
    m_strat = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=np.ones(n))
    np.testing.assert_allclose(m_strat.beta, m_plain.beta, atol=1e-4)
    assert m_strat.is_stratified


def test_partial_likelihood_factorises_over_strata():
    rng = np.random.default_rng(2)
    n = 300
    Z = rng.normal(0, 1, (n, 2))
    x = rng.exponential(1 / np.exp(0.4 * Z[:, 0]))
    c = (rng.random(n) < 0.2).astype(int)
    strata = (Z[:, 0] > 0).astype(int)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strata)
    total = 0.0
    for s in (0, 1):
        mask = strata == s
        sub = sp.CoxPH.fit(x=x[mask], Z=Z[mask], c=c[mask])
        total += float(sub.neg_ll_of(m.beta))
    assert float(m.neg_ll_of(m.beta)) == pytest.approx(total, abs=1e-6)


def test_per_stratum_baselines_differ_and_predict():
    rng = np.random.default_rng(3)
    n = 400
    strat = rng.integers(0, 2, n)
    Z = rng.normal(0, 1, (n, 1))
    base = np.array([2.0, 10.0])[strat]
    lam = np.exp(0.6 * Z[:, 0]) / base
    t = rng.exponential(1 / lam)
    cens = rng.exponential(8)
    x = np.minimum(t, cens)
    c = (cens < t).astype(int)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat)

    assert set(m.strata_labels) == {0, 1}
    # Stratum 1 has a much longer baseline scale, so at a fixed covariate its
    # survival is higher.
    s0 = float(m.sf(2.0, np.array([[0.0]]), stratum=0).ravel()[0])
    s1 = float(m.sf(2.0, np.array([[0.0]]), stratum=1).ravel()[0])
    assert 0.0 < s0 < s1 < 1.0


def test_prediction_requires_stratum():
    x, Z, c, strat = _confounded(4)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat)
    with pytest.raises(ValueError, match="stratified Cox model"):
        m.sf(1.0, np.array([[0.0]]))
    with pytest.raises(ValueError, match="unknown stratum"):
        m.Hf(1.0, np.array([[0.0]]), stratum=99)


def test_stratum_argument_rejected_on_unstratified_model():
    x, Z, c, _ = _confounded(5)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c)
    with pytest.raises(ValueError, match="not stratified"):
        m.sf(1.0, np.array([[0.0]]), stratum=0)


def test_287_diagnostics_are_available_for_stratified():
    # They were refused before #287.
    x, Z, c, strat = _confounded(6)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat)
    assert m.compute_residuals().shape == x.shape
    assert m.robust_summary()["se"].shape == (1,)
    assert m.to_dict()["strata"]


def test_a_stratified_model_saves_and_pickles_every_stratum():
    import pickle

    x, Z, c, strat = _confounded(6)
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat)
    # to_dict keeps every stratum's baseline (schema 4), as pickle does
    restored = sp.from_dict(m.to_dict())
    again = pickle.loads(pickle.dumps(m))
    for k in m.strata_labels:
        for other in (restored, again):
            np.testing.assert_array_equal(
                other.sf([1.0, 2.0], Z[:2], stratum=k),
                m.sf([1.0, 2.0], Z[:2], stratum=k),
            )


def test_fit_from_df_strata_col():
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 300
    strat = rng.integers(0, 2, n)
    z = rng.normal(strat.astype(float), 1.0)
    base = np.array([2.0, 12.0])[strat]
    lam = np.exp(0.7 * z) / base
    t = rng.exponential(1 / lam)
    cens = rng.exponential(10)
    df = pd.DataFrame(
        {
            "time": np.minimum(t, cens),
            "event": (cens < t).astype(int),
            "z": z,
            "site": strat,
        }
    )
    m = sp.CoxPH.fit_from_df(
        df, x_col="time", Z_cols=["z"], c_col="event", strata_col="site"
    )
    assert m.is_stratified
    assert set(m.strata_labels) == {0, 1}
    assert abs(m.beta[0] - 0.7) < 0.2


# ---------------------------------------------------------------------------
# Time-varying prediction uses the stratum's baseline.
# ---------------------------------------------------------------------------


# -- 2. Stratified Cox time-varying prediction uses the stratum's baseline --


def _stratified_cox() -> SemiParametricRegressionModel:
    st = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    xs = np.array([1.0, 2.0, 3.0, 1.5, 2.5, 3.5, 4.5, 4.0])
    zs = np.array([[0.0], [1.0], [0.5], [0.0], [1.0], [0.2], [0.7], [0.3]])
    return CoxPH.fit(x=xs, Z=zs, strata=st)


def test_stratified_predict_tvc_requires_and_uses_stratum():
    ms = _stratified_cox()
    with pytest.raises(ValueError, match="stratum"):
        ms.predict_tvc([0.0], [10.0], [[0.0]], times=[3.0])
    for s in (0, 1):
        _, sf, _ = ms.predict_tvc(
            [0.0], [10.0], [[0.0]], times=[3.0], stratum=s
        )
        np.testing.assert_allclose(sf, ms.sf([3.0], [0.0], stratum=s))
    assert not np.isclose(
        ms.sf([3.0], [0.0], stratum=0), ms.sf([3.0], [0.0], stratum=1)
    )


# -- strata on the time-varying (start-stop) fit -----------------------------


def _rossi_tv():
    import pandas as pd

    path = sp.datasets.__file__.replace("__init__.py", "rossi_tv.csv")
    tv = pd.read_csv(path)
    Z = np.column_stack(
        [
            (tv["employed"] == "yes").astype(float),
            (tv["fin"] == "yes").astype(float),
            tv["age"].astype(float),
            tv["prio"].astype(float),
        ]
    )
    return (
        tv["id"].to_numpy(),
        tv["start"].to_numpy(float),
        tv["stop"].to_numpy(float),
        1 - tv["event"].to_numpy(),
        Z,
        (tv["wexp"] == "yes").astype(int).to_numpy(),
    )


def test_fit_tvc_strata_matches_lifelines_on_rossi():
    # lifelines 0.30.3, CoxTimeVaryingFitter(strata=["wexp"]) on the
    # employment start-stop data (employed, fin, age, prio): these
    # coefficients and log partial likelihood -564.4335958743795; its
    # log_likelihood_ratio_test() is 56.67904876355351 on 4 df.
    i, xl, xr, c, Z, wexp = _rossi_tv()
    # In a shuffled row order, which the strata must follow.
    order = np.random.default_rng(1).permutation(i.size)
    model = CoxPH.fit_tvc(
        i[order],
        xl[order],
        xr[order],
        c[order],
        Z[order],
        strata=wexp[order],
    )
    np.testing.assert_allclose(
        model.params,
        [
            -1.3383205729508818,
            -0.33605623143948243,
            -0.04860157569671816,
            0.07979069881488002,
        ],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.log_likelihood, -564.4335958743795, rtol=1e-10
    )
    res = model.likelihood_ratio_test()
    np.testing.assert_allclose(res["statistic"], 56.67904876355351, rtol=1e-8)
    assert model.is_stratified and model.is_tvc
    assert sorted(model.strata_labels) == [0, 1]


def test_fit_tvc_strata_is_fit_with_strata_and_entry_times():
    i, xl, xr, c, Z, wexp = _rossi_tv()
    keep = i <= 120  # a quick subset
    i, xl, xr, c, Z, wexp = (a[keep] for a in (i, xl, xr, c, Z, wexp))
    tvc = CoxPH.fit_tvc(i, xl, xr, c, Z, strata=wexp)
    direct = CoxPH.fit(xr, Z, c=c, tl=xl, strata=wexp)
    np.testing.assert_allclose(tvc.params, direct.params, rtol=1e-10)
    path = sp.StepSchedule.constant([1.0, 0.0, 25.0, 3.0])
    np.testing.assert_allclose(
        tvc.sf_tvc([10.0, 30.0], path, stratum=1),
        direct.sf([10.0, 30.0], [1.0, 0.0, 25.0, 3.0], stratum=1),
        rtol=1e-10,
    )


def test_fit_tvc_from_df_takes_a_strata_column():
    import pandas as pd

    i, xl, xr, c, Z, wexp = _rossi_tv()
    keep = i <= 120
    df = pd.DataFrame(
        {
            "id": i[keep],
            "start": xl[keep],
            "stop": xr[keep],
            "c": c[keep],
            "emp": Z[keep, 0],
            "w": wexp[keep],
        }
    )
    by_df = CoxPH.fit_tvc_from_df(
        df, "id", "start", "stop", "c", Z_cols=["emp"], strata_col="w"
    )
    by_arrays = CoxPH.fit_tvc(
        i[keep], xl[keep], xr[keep], c[keep], Z[keep, :1], strata=wexp[keep]
    )
    np.testing.assert_allclose(by_df.params, by_arrays.params, rtol=1e-12)


def test_fit_tvc_strata_refusals():
    i, xl, xr, c, Z = [0, 0, 1], [0, 2, 0], [2, 5, 3], [1, 0, 0], [0, 1, 0]
    with pytest.raises(ValueError, match="'strata'"):
        CoxPH.fit_tvc(i, xl, xr, c, Z, strata=[0, 1])
    with pytest.raises(ValueError, match="missing"):
        CoxPH.fit_tvc(i, xl, xr, c, Z, strata=["a", None, "b"])


def test_fit_tvc_strata_survives_pickle_and_to_dict():
    """Audit C12. A stratified ``fit_tvc`` model pickles with its strata
    labels, each stratum's baseline and its ``sf_tvc`` unchanged, and
    round-trips through ``to_dict`` / ``from_dict`` (#287)."""
    import pickle

    i, xl, xr, c, Z, wexp = _rossi_tv()
    keep = i <= 120  # the quick subset of the test above
    i, xl, xr, c, Z, wexp = (a[keep] for a in (i, xl, xr, c, Z, wexp))
    model = CoxPH.fit_tvc(i, xl, xr, c, Z, strata=wexp)
    restored = pickle.loads(pickle.dumps(model))
    assert list(restored.strata_labels) == list(model.strata_labels)
    assert restored.strata_baselines.keys() == model.strata_baselines.keys()
    for k, baseline in model.strata_baselines.items():
        assert restored.strata_baselines[k].keys() == baseline.keys()
        for name, value in baseline.items():
            np.testing.assert_allclose(
                np.asarray(restored.strata_baselines[k][name], float),
                np.asarray(value, float),
                rtol=1e-12,
            )
    path = sp.StepSchedule.constant([1.0, 0.0, 25.0, 3.0])
    for k in model.strata_labels:
        np.testing.assert_allclose(
            restored.sf_tvc([10.0, 30.0], path, stratum=k),
            model.sf_tvc([10.0, 30.0], path, stratum=k),
            rtol=1e-12,
        )
    loaded = sp.from_dict(model.to_dict())
    for k in model.strata_labels:
        np.testing.assert_array_equal(
            loaded.sf_tvc([10.0, 30.0], path, stratum=k),
            model.sf_tvc([10.0, 30.0], path, stratum=k),
        )


# ---------------------------------------------------------------------------
# Residuals, diagnose(), robust errors, concordance and saving (#287); the
# values against R are in tests/reference/test_stratified_cox.py.
# ---------------------------------------------------------------------------


def _two_strata():
    """R's lung data (165 deaths), stratified by sex."""
    from surpyval.datasets import load_lung

    d = load_lung().dropna(subset=["ph.ecog"])
    x, c = d["time"].values.astype(float), 1 - d["status"].values
    Z, strat = d[["age"]].values.astype(float), d["sex"].values
    return sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat), x, Z, c, strat


def test_287_residuals_are_each_strata_own_fit():
    # Within a stratum, the risk sets are the stratum's alone: its rows'
    # martingale and score residuals are those of an unstratified fit to
    # them, at the shared coefficients.
    from surpyval.univariate.regression.proportional_hazards import (
        diagnostics,
    )

    m, x, Z, c, strat = _two_strata()
    mart = m.compute_residuals("martingale")
    score = diagnostics.compute_residuals(m, "score")
    for k, s in enumerate(m.strata_labels):
        rows = strat == s
        sub = {"x": x[rows], "c": c[rows], "n": np.ones(rows.sum())}
        sub.update(Z=Z[rows] - m._fit_center, tl=np.full(rows.sum(), -np.inf))
        expected = diagnostics._stratum_residuals(
            sub, np.asarray(m.beta), m.tie_method, "martingale"
        )
        np.testing.assert_allclose(mart[rows], expected)
    # Martingale residuals sum to 0 in each stratum, and the score
    # residuals over every row to the score at the fit, 0.
    for s in m.strata_labels:
        assert abs(mart[strat == s].sum()) < 1e-8
    np.testing.assert_allclose(score.sum(axis=0), 0, atol=1e-6)


def test_287_diagnose_runs_on_a_stratified_fit(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    m = _two_strata()[0]
    d = m.diagnose(random_state=1)
    assert {"proportional_hazards", "influence", "calibration"} <= set(
        d.table["check"]
    )
    assert any("stratified" in note for note in d.notes)
    d.plot()


def test_287_robust_errors_and_summary():
    m = _two_strata()[0]
    out = m.robust_summary()
    assert out["se"].shape == (1,) and np.all(out["se"] > 0)


def test_287_concordance_within_strata_and_on_new_data():
    m, x, Z, c, strat = _two_strata()
    own = m.concordance()
    assert own == pytest.approx(m.concordance(x, c, Z, strata=strat))
    with pytest.raises(ValueError, match="together"):
        m.concordance(x, c, Z)
    with pytest.raises(ValueError, match="unknown stratum"):
        m.concordance(x, c, Z, strata=np.full(x.size, 99))
    plain = sp.CoxPH.fit(x=x, Z=Z, c=c)
    with pytest.raises(ValueError, match="strata"):
        plain.concordance(x, c, Z, strata=strat)


def test_287_save_and_load_keep_every_stratum():
    import json

    m = _two_strata()[0]
    d = m.to_dict()
    assert d["schema"] == 4
    r = sp.from_dict(json.loads(json.dumps(d)))
    t = np.array([50.0, 200.0, 800.0])
    assert r.is_stratified and r.strata_labels == m.strata_labels
    for s in m.strata_labels:
        np.testing.assert_array_equal(
            r.sf(t, [[60.0]], stratum=s), m.sf(t, [[60.0]], stratum=s)
        )
    with pytest.raises(ValueError, match="does not keep"):
        r.compute_residuals()


def test_287_string_labels_round_trip():
    x, Z, c, strat = _confounded(9)
    labels = np.array(["a", "b", "c"])[strat]
    m = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=labels)
    r = sp.from_json(m.to_json())
    np.testing.assert_array_equal(
        r.Hf([1.0, 3.0], [[0.0]], stratum="b"),
        m.Hf([1.0, 3.0], [[0.0]], stratum="b"),
    )


def test_287_an_older_reader_refuses_a_stratified_dict():
    from surpyval.serialisation import required_schema

    d = _two_strata()[0].to_dict()
    assert required_schema(d) == 4
    d.pop("strata")
    assert required_schema(d) < 4


def test_285_stratified_random_draws_from_the_stratum():
    from surpyval.tests._helpers import KS_BAND_20000, ks_distance

    x, Z, c, strat = _confounded(3)
    model = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strat)
    for s in model.strata_labels:
        draws, _ = model.random(20_000, [[0.5]], random_state=1, stratum=s)
        assert np.isin(
            draws[np.isfinite(draws)], model.strata_baselines[s]["x"]
        ).all()
        d = ks_distance(draws, lambda t: model.ff(t, [[0.5]], s))
        assert d <= KS_BAND_20000, (s, d)
    with pytest.raises(ValueError, match="stratum"):
        model.random(3, [[0.5]])
    with pytest.raises(ValueError, match="unknown stratum"):
        model.random(3, [[0.5]], stratum="nope")
    assert np.isnan(model.random(2, [[0.5]], stratum=np.nan)[0]).all()


@pytest.mark.parametrize("name", ["c", "n", "tl"])
def test_issue_1602_stratified_cox_refuses_a_short_array_naming_it(name):
    # The per-stratum split indexed it with a mask of the rows: a bare
    # IndexError.
    import surpyval as sp

    x = np.arange(1.0, 13.0)
    Z = np.linspace(-1.0, 1.0, 12)[:, None] ** 2
    strata = np.repeat(["a", "b"], 6)
    short = {"c": np.zeros(11), "n": np.ones(11), "tl": np.zeros(11)}[name]
    with pytest.raises(ValueError, match=f"'{name}' must be the same length"):
        sp.CoxPH.fit(x, Z, strata=strata, **{name: short})


def test_issue_1602_stratified_cox_takes_scalar_c_n_and_tl():
    # A scalar n=1 or tl=0, valid for every fit, was the per-stratum
    # boolean mask's bare IndexError with strata.
    import warnings

    import numpy as np

    import surpyval as sp

    rng = np.random.default_rng(1602)
    x = rng.weibull(2.0, 40) * 10.0
    Z = rng.normal(size=(40, 1))
    c = (rng.random(40) < 0.2).astype(int)
    s = np.repeat([0, 1], 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = sp.CoxPH.fit(x, Z, c, strata=s).params
        for kwargs in (dict(n=1), dict(tl=0.0)):
            np.testing.assert_array_equal(
                sp.CoxPH.fit(x, Z, c, strata=s, **kwargs).params, base
            )
        np.testing.assert_array_equal(
            sp.CoxPH.fit(x, Z, 0, strata=s).params,
            sp.CoxPH.fit(x, Z, np.zeros(40, dtype=int), strata=s).params,
        )


def _one_stratum_without_events(seed=20261209):
    """60 units: rows 0-39 in stratum "A", rows 40-59 in "B", every unit
    of "B" censored."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(60, 1))
    x = rng.weibull(1.5, 60) * 10.0 * np.exp(-0.5 * Z[:, 0])
    c = np.zeros(60, dtype=int)
    c[40:] = 1
    strata = np.array(["A"] * 40 + ["B"] * 20)
    return x, Z, c, strata


def test_a_stratum_without_events_warns_and_still_fits():
    """The maintainer's decision of 9 Dec 2026: the fit goes on (survival
    1, bounds [1, 1] in the stratum) and warns once, naming the stratum
    with its number of units, what its reading means and what to do."""
    x, Z, c, strata = _one_stratum_without_events()
    with pytest.warns(UserWarning, match="No events in ") as caught:
        model = CoxPH.fit(x, Z, c, strata=strata)
    mine = [str(w.message) for w in caught if "No events in" in str(w.message)]
    assert len(mine) == 1, mine
    said = mine[0]
    assert said.startswith("No events in 1 of 2 strata: 'B' (20 units).")
    assert "'A'" not in said
    assert "baseline survival is undefined" in said
    assert "with bounds [1, 1]" in said
    assert "Merge the stratum with another" in said
    assert "strata=None" in said
    # points at the caller, not at the package
    assert [
        w.filename for w in caught if "No events in" in str(w.message)
    ] == [__file__]
    # the fit is unchanged: survival 1 and bounds [1, 1] in the stratum
    assert np.all(model.sf([1.0, 5.0, 10.0], [[0.0]], stratum="B") == 1.0)
    assert np.all(model.cb(5.0, [[0.0]], stratum="B") == 1.0)
    assert model.sf(5.0, [[0.0]], stratum="A") < 1.0


def test_every_stratum_without_events_is_named_in_one_warning():
    x, Z, c, strata = _one_stratum_without_events()
    strata = strata.copy()
    strata[50:] = "C"
    n = np.ones(60)
    n[50] = 3.0
    with pytest.warns(UserWarning, match="No events in ") as caught:
        CoxPH.fit(x, Z, c, n, strata=strata)
    mine = [str(w.message) for w in caught if "No events in" in str(w.message)]
    assert len(mine) == 1, mine
    assert mine[0].startswith(
        "No events in 2 of 3 strata: 'B' (10 units), 'C' (12 units)."
    )
    assert "Merge the strata with another" in mine[0]


def test_strata_with_events_do_not_warn():
    x, Z, c, strata = _one_stratum_without_events()
    c = c.copy()
    c[45] = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CoxPH.fit(x, Z, c, strata=strata)
    assert not [w for w in caught if "No events in" in str(w.message)]


def test_a_stratum_without_events_counts_units_not_episodes():
    """Fits that split units into episodes (time_interaction, fit_tvc)
    warn once, counting each unit once."""
    x, Z, c, strata = _one_stratum_without_events()
    with pytest.warns(UserWarning, match="No events in ") as caught:
        CoxPH.fit(x, Z, c, strata=strata, time_interaction={0: "log"})
    mine = [str(w.message) for w in caught if "No events in" in str(w.message)]
    assert len(mine) == 1 and "'B' (20 units)" in mine[0], mine
    # each unit as two episodes, split at half its time
    i = np.r_[np.arange(60), np.arange(60)]
    xl = np.r_[np.zeros(60), x / 2]
    xr = np.r_[x / 2, x]
    c_ep = np.r_[np.ones(60, dtype=int), c]
    with pytest.warns(UserWarning, match="No events in ") as caught:
        CoxPH.fit_tvc(
            i, xl, xr, c_ep, np.r_[Z, Z], strata=np.r_[strata, strata]
        )
    mine = [str(w.message) for w in caught if "No events in" in str(w.message)]
    assert len(mine) == 1 and "'B' (20 units)" in mine[0], mine


def test_issue_1623_hf_is_zero_after_each_strata_last_time():
    # Each stratum's own last time: the earlier-ending stratum's hf is 0
    # after its last time though the other stratum's data go on.
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(60, 1))
    s = np.repeat(["a", "b"], 30)
    x = rng.weibull(1.5, 60) * np.where(s == "a", 5.0, 20.0)
    m = CoxPH.fit(x, Z, strata=s)
    for k in ("a", "b"):
        last = x[s == k].max()
        h_last = m.hf(last, [0.0], stratum=k)
        assert h_last == pytest.approx(m.strata_baselines[k]["h0"][-1])
        assert h_last > 0
        h = m.hf([np.nextafter(last, np.inf), last + 1, 1e3], [0.0], k)
        np.testing.assert_array_equal(h, 0.0)
    # The rule is the stratum's: stratum a ends inside stratum b's data.
    assert x[s == "a"].max() < x[s == "b"].max()
    assert np.isnan(m.hf(1e3, [0.0], stratum=np.nan))


def test_every_stratified_route_warns_once_with_the_count():
    """fit_from_df, the penalised and Firth fits and fit_tvc_penalised
    warn as fit does, once; a 2-D column of counts fits as before."""
    import pandas as pd

    x, Z, c, strata = _one_stratum_without_events()
    df = pd.DataFrame({"x": x, "z": Z[:, 0], "c": c, "g": strata})
    i = np.r_[np.arange(60), np.arange(60)]
    routes = {
        "fit_from_df": lambda: CoxPH.fit_from_df(
            df, x_col="x", Z_cols=["z"], c_col="c", strata_col="g"
        ),
        "penalizer": lambda: CoxPH.fit(x, Z, c, strata=strata, penalizer=0.1),
        "firth": lambda: CoxPH.fit(x, Z, c, strata=strata, firth=True),
        "fit_tvc penalised": lambda: CoxPH.fit_tvc(
            i,
            np.r_[np.zeros(60), x / 2],
            np.r_[x / 2, x],
            np.r_[np.ones(60, dtype=int), c],
            np.r_[Z, Z],
            strata=np.r_[strata, strata],
            penalizer=0.1,
        ),
        "2-D n": lambda: CoxPH.fit(x, Z, c, np.ones((60, 1)), strata=strata),
    }
    for name, route in routes.items():
        with pytest.warns(UserWarning, match="No events in ") as caught:
            route()
        mine = [
            str(w.message) for w in caught if "No events in" in str(w.message)
        ]
        assert len(mine) == 1, (name, mine)
        assert "'B' (20 units)" in mine[0], (name, mine)


def test_fits_that_form_their_own_strata_do_not_give_this_warning():
    """A Prentice-Williams-Peterson fit's strata are event numbers, whose
    last often holds only the censored tail; its user gave no strata, so
    the warning's advice (strata=None) does not apply and it is not
    given."""
    x = [5, 9, 12, 3, 6, 8, 12, 7, 12, 2, 4, 9, 12, 6, 10, 12, 12]
    i = [1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6]
    c = [0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1]
    Z = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.PrenticeWilliamsPeterson.fit(x, Z, i=i, c=c)
    assert len(model.strata) > 3  # the last stratum holds no event
    assert not [w for w in caught if "No events in" in str(w.message)]
