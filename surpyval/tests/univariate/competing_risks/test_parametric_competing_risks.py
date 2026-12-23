"""Parametric competing risks.

A parametric distribution is fitted to each cause's cause-specific hazard
(with the other causes' events treated as right-censored), and the smooth
cumulative-incidence functions are assembled from them. The tests check that
the per-cause parameters are recovered from latent-minimum data, that the
parametric CIFs agree with the nonparametric estimator, that the cause CIFs
sum to the all-cause failure probability ``1 - S``, and that the input
validation and the per-cause distribution mapping behave.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from surpyval import Exponential, LogNormal, Weibull
from surpyval.univariate.competing_risks import (
    CompetingRisks,
    ParametricCompetingRisks,
)


def _simulate(N, seed, cens=60.0):
    """Two-cause latent-minimum data: cause 1 ~ Weibull(30, 2.0), cause 2 ~
    Weibull(45, 1.2), with administrative right-censoring at ``cens``."""
    # ``Weibull.random`` draws from numpy's *global* state, so seeding a
    # local Generator left every one of these simulations unseeded and
    # order-dependent -- the `seed` argument had no effect at all, and an
    # unlucky draw could fail the tolerance-based assertions depending on
    # which tests ran before.
    np.random.seed(seed)
    t1 = Weibull.random(N, 30.0, 2.0)
    t2 = Weibull.random(N, 45.0, 1.2)
    t = np.minimum(t1, t2)
    cause = np.where(t1 < t2, 1, 2)
    c = np.where(t > cens, 1, 0)
    x = np.where(c == 1, cens, t)
    e = np.array(
        [None if ci == 1 else ei for ci, ei in zip(c, cause)], dtype=object
    )
    return x, e, c


def test_recovers_per_cause_parameters():
    x, e, c = _simulate(6000, 0)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    assert model.causes == [1, 2]
    assert np.allclose(model.models[1].params, [30.0, 2.0], rtol=0.1)
    assert np.allclose(model.models[2].params, [45.0, 1.2], rtol=0.12)


def test_cif_agrees_with_nonparametric():
    x, e, c = _simulate(6000, 1)
    par = ParametricCompetingRisks.fit(x, e, c=c)
    nonp = CompetingRisks.fit(x, e, c=c)
    grid = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    for k in (1, 2):
        assert np.allclose(par.cif(grid, k), nonp.cif(grid, k), atol=0.03)


def test_cifs_sum_to_all_cause_incidence():
    x, e, c = _simulate(4000, 2)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    grid = np.linspace(1.0, 55.0, 25)
    total = sum(model.cif(grid, k) for k in model.causes)
    assert np.allclose(total, model.ff(grid), atol=1e-3)


def test_probability_of_cause_sums_to_one():
    x, e, c = _simulate(4000, 3)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    probs = [model.probability_of_cause(k) for k in model.causes]
    assert np.isclose(sum(probs), 1.0, atol=1e-3)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_all_cause_survival_is_product_of_cause_survivals():
    x, e, c = _simulate(3000, 4)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    grid = np.array([5.0, 15.0, 25.0, 40.0])
    prod = model.models[1].sf(grid) * model.models[2].sf(grid)
    assert np.allclose(model.sf(grid), prod)
    assert np.allclose(model.ff(grid), 1.0 - prod)


def test_iif_is_subdistribution_density():
    x, e, c = _simulate(2000, 5)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    grid = np.array([8.0, 20.0, 35.0])
    # f_1^sub = f_1 * S_2
    expected = model.models[1].df(grid) * model.models[2].sf(grid)
    assert np.allclose(model.iif(grid, 1), expected)


def test_hazards_sum_to_all_cause_hazard():
    x, e, c = _simulate(2000, 6)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    grid = np.array([10.0, 20.0, 30.0])
    assert np.allclose(model.hf(grid), model.hf(grid, 1) + model.hf(grid, 2))
    assert np.allclose(model.Hf(grid), model.Hf(grid, 1) + model.Hf(grid, 2))


def test_per_cause_distribution_mapping():
    x, e, c = _simulate(3000, 7)
    model = ParametricCompetingRisks.fit(
        x, e, c=c, dist={1: Weibull, 2: Exponential}
    )
    assert model.models[1].dist.name == "Weibull"
    assert model.models[2].dist.name == "Exponential"


def test_cif_scalar_and_vector():
    x, e, c = _simulate(1500, 8)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    scalar = model.cif(25.0, 1)
    assert np.ndim(scalar) == 0
    vec = model.cif(np.array([25.0]), 1)
    assert np.ndim(vec) == 1
    assert np.isclose(scalar, vec[0])


def test_random_returns_time_and_cause():
    x, e, c = _simulate(2000, 9)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    draws = model.random(500, random_state=0)
    assert draws.dtype.names == ("x", "e")
    assert np.all(draws["x"] > 0)
    assert set(np.unique(draws["e"])).issubset(set(model.causes))


def test_goodness_of_fit_sums_over_causes():
    x, e, c = _simulate(2000, 10)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    assert np.isclose(
        model.neg_ll(),
        model.models[1].neg_ll() + model.models[2].neg_ll(),
    )
    assert np.isfinite(model.aic())
    assert np.isfinite(model.bic())


def test_bic_is_the_joint_criterion():
    # 2 neg_ll + K ln(n): K the parameters of every cause (Weibull 2 +
    # Exponential 1), n the observed failures of any cause, weighted by
    # their counts. It was the sum of the causes' BICs, each charged ln of
    # its own cause's failures (here 1.9 below the joint value).
    import json

    import surpyval

    x, e, c = _simulate(400, 12)
    n = np.where(np.arange(x.size) % 5 == 0, 2, 1)
    model = ParametricCompetingRisks.fit(
        x, e, c=c, n=n, dist={1: Weibull, 2: Exponential}
    )
    neg_ll = model.models[1].neg_ll() + model.models[2].neg_ll()
    failures = n[c == 0].sum()
    expected = 2 * neg_ll + 3 * np.log(failures)
    assert model.bic() == pytest.approx(expected, rel=1e-12)
    assert model.aic() == pytest.approx(2 * neg_ll + 2 * 3, rel=1e-12)
    old = model.models[1].bic() + model.models[2].bic()
    assert model.bic() - old > 1.0

    # The same from the separately fitted causes, and after a strict-JSON
    # round trip without the data.
    assembled = ParametricCompetingRisks.from_fitted(model.models)
    assert assembled.bic() == pytest.approx(expected, rel=1e-12)
    text = json.dumps(model.to_dict(), allow_nan=False)
    restored = surpyval.from_dict(json.loads(text))
    assert restored.bic() == pytest.approx(expected, rel=1e-12)


def test_fit_from_df():
    x, e, c = _simulate(2000, 11)
    df = pd.DataFrame({"time": x, "cause": e, "cens": c})
    model = ParametricCompetingRisks.fit_from_df(
        df, x_col="time", e_col="cause", c_col="cens"
    )
    assert model.causes == [1, 2]
    assert np.allclose(model.models[1].params, [30.0, 2.0], rtol=0.15)


def test_three_causes():
    # As in ``_simulate``: the draws come from numpy's global state, so
    # that is what has to be seeded.
    np.random.seed(12)
    N = 5000
    t1 = Weibull.random(N, 20.0, 1.5)
    t2 = Weibull.random(N, 30.0, 2.0)
    t3 = LogNormal.random(N, 3.5, 0.4)
    stack = np.column_stack([t1, t2, t3])
    idx = np.argmin(stack, axis=1)
    x = stack[np.arange(N), idx]
    e = np.array([idx_i + 1 for idx_i in idx], dtype=object)
    model = ParametricCompetingRisks.fit(
        x, e, dist={1: Weibull, 2: Weibull, 3: LogNormal}
    )
    assert model.causes == [1, 2, 3]
    probs = [model.probability_of_cause(k) for k in model.causes]
    assert np.isclose(sum(probs), 1.0, atol=1e-3)


# --- validation -----------------------------------------------------------


def test_rejects_event_on_censored_row():
    # A censored row (c = 1) must carry event None.
    with pytest.raises(ValueError, match="None"):
        ParametricCompetingRisks.fit(
            x=[1.0, 2.0, 3.0], e=[1, 2, 1], c=[0, 0, 1]
        )


def test_rejects_none_on_observed_row():
    with pytest.raises(ValueError, match="None"):
        ParametricCompetingRisks.fit(
            x=[1.0, 2.0, 3.0], e=[1, None, 1], c=[0, 0, 0]
        )


def test_rejects_an_exact_failure_without_a_cause():
    # A window from an unknown cause is taken (fitted jointly, by the
    # all-cause survival over it); an exact failure needs its cause.
    with pytest.raises(ValueError, match="needs its cause"):
        ParametricCompetingRisks.fit(
            x=[[1.0, 1.0], [2.0, 3.0], [3.0, 3.0]],
            e=[1, None, None],
            c=[0, 2, 0],
        )


def test_rejects_no_events():
    with pytest.raises(ValueError, match="No observed events"):
        ParametricCompetingRisks.fit(x=[1.0, 2.0], e=[None, None], c=[1, 1])


def test_unknown_cause_raises():
    x, e, c = _simulate(1000, 13)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    with pytest.raises(ValueError, match="Unknown cause"):
        model.cif(10.0, 99)


# --- from_fitted: assemble from pre-fitted per-cause models ----------------


def _fit_cause(x, e, c, cause, dist):
    """Fit ``dist`` to one cause's cause-specific hazard (its events observed,
    every other event and every censored unit right-censored)."""
    c_k = np.where((np.asarray(e, dtype=object) == cause) & (c == 0), 0, 1)
    return dist.fit(x=x, c=c_k)


def test_from_fitted_matches_fit():
    # Fitting each cause by hand and assembling with from_fitted must give
    # the same model as fit() doing it internally.
    x, e, c = _simulate(5000, 20)
    m1 = _fit_cause(x, e, c, 1, Weibull)
    m2 = _fit_cause(x, e, c, 2, Weibull)
    assembled = ParametricCompetingRisks.from_fitted({1: m1, 2: m2})
    fitted = ParametricCompetingRisks.fit(x, e, c=c)
    assert assembled.causes == [1, 2]
    grid = np.array([10.0, 25.0, 40.0])
    for k in (1, 2):
        assert np.allclose(assembled.cif(grid, k), fitted.cif(grid, k))


def test_from_fitted_heterogeneous_families():
    # A different distribution family per cause.
    x, e, c = _simulate(5000, 21)
    m1 = _fit_cause(x, e, c, 1, Weibull)
    m2 = _fit_cause(x, e, c, 2, LogNormal)
    model = ParametricCompetingRisks.from_fitted({1: m1, 2: m2})
    assert model.models[1].dist.name == "Weibull"
    assert model.models[2].dist.name == "LogNormal"
    # still a coherent competing-risks model: CIFs sum to 1 - S
    grid = np.linspace(1.0, 55.0, 20)
    total = sum(model.cif(grid, k) for k in model.causes)
    assert np.allclose(total, model.ff(grid), atol=1e-3)


def test_from_fitted_agrees_with_nonparametric():
    x, e, c = _simulate(6000, 22)
    m1 = _fit_cause(x, e, c, 1, Weibull)
    m2 = _fit_cause(x, e, c, 2, LogNormal)
    model = ParametricCompetingRisks.from_fitted({1: m1, 2: m2})
    nonp = CompetingRisks.fit(x, e, c=c)
    grid = np.array([15.0, 25.0, 35.0, 45.0])
    for k in (1, 2):
        assert np.allclose(model.cif(grid, k), nonp.cif(grid, k), atol=0.03)


def test_from_fitted_sequence_gives_positional_causes():
    m0 = Weibull.from_params([30.0, 2.0])
    m1 = LogNormal.from_params([3.6, 0.4])
    model = ParametricCompetingRisks.from_fitted([m0, m1])
    assert model.causes == [0, 1]
    assert model.models[0].dist.name == "Weibull"


def test_from_fitted_all_causes_cured_gives_never_fail_units():
    # Every cause carries a cure fraction, so all-cause survival stays
    # positive: some units never fail, and the cause probabilities sum to
    # 1 - S(inf) < 1 rather than to one.
    a = Weibull.from_params([15.0, 2.5], lfp_p=0.6)  # 60% ever fail from a
    b = Weibull.from_params([25.0, 1.5], lfp_p=0.5)  # 50% ever fail from b
    model = ParametricCompetingRisks.from_fitted([a, b])
    probs = [model.probability_of_cause(k) for k in model.causes]
    # S(inf) = 0.4 * 0.5 = 0.2, so incidence sums to ~0.8
    assert np.isclose(sum(probs), 0.8, atol=1e-2)
    assert np.isclose(model.ff(1e6), 0.8, atol=1e-3)
    draws = model.random(4000, random_state=0)
    never = ~np.isfinite(draws["x"])
    assert np.isclose(never.mean(), 0.2, atol=0.03)
    # never-fail units carry no cause
    assert all(e is None for e in draws["e"][never])
    assert all(e in model.causes for e in draws["e"][~never])


def test_from_fitted_rejects_empty():
    with pytest.raises(ValueError, match="At least one cause"):
        ParametricCompetingRisks.from_fitted({})


def test_from_fitted_rejects_non_model():
    class NotAModel:
        pass

    with pytest.raises(ValueError, match="does not look like"):
        ParametricCompetingRisks.from_fitted({1: NotAModel()})


# --- censoring: a missing event (None / NaN) is a censored observation -----


def test_nan_marks_censored_like_none():
    # NaN in the event vector is treated the same as None -- a censored
    # observation with no attributed cause.
    x, e, c = _simulate(4000, 30)
    e_none = np.asarray(e, dtype=object)
    e_nan = np.array(
        [np.nan if ev is None else ev for ev in e_none], dtype=object
    )
    from_none = ParametricCompetingRisks.fit(x, e_none, c=c)
    from_nan = ParametricCompetingRisks.fit(x, e_nan, c=c)
    assert from_nan.causes == from_none.causes
    for k in from_none.causes:
        assert np.allclose(
            from_nan.models[k].params, from_none.models[k].params
        )


def test_derives_censoring_from_missing_event():
    # Omitting c derives it from e: a missing event is censored, an event
    # present is observed. The result must match passing c explicitly.
    x, e, c = _simulate(4000, 31)
    derived = ParametricCompetingRisks.fit(x, e)  # no c
    explicit = ParametricCompetingRisks.fit(x, e, c=c)
    assert derived.causes == explicit.causes
    for k in explicit.causes:
        assert np.allclose(derived.models[k].params, explicit.models[k].params)


def test_derives_censoring_from_nan_without_c():
    x, e, c = _simulate(3000, 32)
    e_nan = np.array([np.nan if ev is None else ev for ev in e], dtype=object)
    model = ParametricCompetingRisks.fit(x, e_nan)  # no c, NaN censored
    assert model.causes == [1, 2]
    # the censored rows are still in the risk set for each cause
    n_cens = int(np.sum(~np.isfinite(np.asarray(e_nan, dtype=float))))
    assert n_cens > 0


def test_fit_from_df_with_nan_causes_and_no_censoring_column():
    # The natural pandas representation: the cause column carries NaN for
    # censored rows and there is no separate censoring column.
    x, e, c = _simulate(3000, 33)
    cause_col = [np.nan if ev is None else ev for ev in e]
    df = pd.DataFrame({"time": x, "cause": cause_col})
    model = ParametricCompetingRisks.fit_from_df(
        df, x_col="time", e_col="cause"
    )
    assert len(model.causes) == 2
    # recovers the cause-1 Weibull truth despite censoring being implicit
    k1 = model.causes[0]
    assert np.allclose(model.models[k1].params, [30.0, 2.0], rtol=0.15)


def test_nonparametric_also_derives_censoring():
    # The same missing-event / derived-c handling applies to the
    # nonparametric estimator (it shares the input validator).
    x, e, c = _simulate(3000, 34)
    e_nan = np.array([np.nan if ev is None else ev for ev in e], dtype=object)
    derived = CompetingRisks.fit(x, e_nan)  # no c, NaN censored
    explicit = CompetingRisks.fit(x, e, c=c)
    grid = np.array([10.0, 20.0, 30.0, 40.0])
    for k in (1, 2):
        assert np.allclose(derived.cif(grid, k), explicit.cif(grid, k))


# ---------------------------------------------------------------------------
# The cumulative incidences are accurate over a wide query,
# sum to ``ff``, keep their shapes, and handle cure fractions.
# ---------------------------------------------------------------------------


@pytest.fixture
def _no_runtime_warnings():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.usefixtures("_no_runtime_warnings")
def test_parametric_cif_accurate_over_a_wide_query():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": Exponential.from_params([0.1]),
            "b": Exponential.from_params([0.3]),
        }
    )
    t = np.array([0.01, 0.1, 1.0, 1e4])
    true = 0.1 / 0.4 * (1 - np.exp(-0.4 * t))
    np.testing.assert_allclose(model.cif(t, "a"), true, rtol=1e-9)
    # every value is independent of the other requested times
    alone = [model.cif(ti, "a") for ti in t]
    np.testing.assert_allclose(model.cif(t, "a"), alone, rtol=1e-12)


@pytest.mark.usefixtures("_no_runtime_warnings")
def test_parametric_cifs_sum_to_ff_with_infinite_density_at_zero():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": Weibull.from_params([10, 0.5]),
            "b": Weibull.from_params([20, 0.7]),
        }
    )
    t = np.array([0.01, 1.0, 10.0, 100.0])
    total = model.cif(t, "a") + model.cif(t, "b")
    np.testing.assert_allclose(total, model.ff(t), rtol=1e-9)
    p = model.probability_of_cause("a") + model.probability_of_cause("b")
    assert p == pytest.approx(1.0, abs=1e-9)


@pytest.mark.usefixtures("_no_runtime_warnings")
def test_probability_of_cause_heavy_tailed_lognormals():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": LogNormal.from_params([0, 3]),
            "b": LogNormal.from_params([1, 3]),
        }
    )
    pa = model.probability_of_cause("a")
    pb = model.probability_of_cause("b")
    # P(T_a < T_b) for independent lognormals
    assert pa == pytest.approx(norm.cdf(1 / np.sqrt(18)), abs=1e-9)
    assert pa + pb == pytest.approx(1.0, abs=1e-9)


def test_parametric_cif_shapes_and_edges():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": Weibull.from_params([10, 2]),
            "b": Exponential.from_params([0.05]),
        }
    )
    assert isinstance(model.cif(5.0, "a"), float)
    grid = np.array([[1.0, 5.0], [10.0, 20.0]])
    out = model.cif(grid, "a")
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out.ravel(), model.cif(grid.ravel(), "a"))
    assert model.cif([-5.0, 0.0], "a").tolist() == [0.0, 0.0]
    assert model.cif(np.inf, "a") == pytest.approx(
        model.probability_of_cause("a")
    )


def test_parametric_cure_fraction_probabilities():
    cured = Weibull.from_params([5, 2], lfp_p=0.4)
    model = ParametricCompetingRisks.from_fitted(
        {"a": cured, "b": Weibull.from_params([8, 3], lfp_p=0.5)}
    )
    total = model.probability_of_cause("a") + model.probability_of_cause("b")
    # 1 - P(never fails) = 1 - 0.6 * 0.5
    assert total == pytest.approx(0.7, abs=1e-9)


def test_parametric_fit_dist_dict_must_cover_every_cause():
    with pytest.raises(ValueError, match="no distribution for the cause"):
        ParametricCompetingRisks.fit(
            [1, 2, 3, 4], ["a", "b", "a", "b"], dist={"a": Weibull}
        )


def test_571_left_truncation_recovers_the_causes():
    # Units seen only from the start of the records (delayed entry):
    # ParametricCompetingRisks.fit took no ``tl`` (#571). Left truncation
    # factorises across causes, so each cause is the univariate fit with
    # the same entry times, and the truncation removes the bias of
    # ignoring it (bearing shape 2.59 and gear 1.56 against 2.5 and 1.3).
    rng = np.random.default_rng(1)
    N = 4000
    t1 = 20 * rng.weibull(2.5, N)
    t2 = 30 * rng.weibull(1.3, N)
    x = np.minimum(t1, t2)
    e = np.where(t1 < t2, "bearing", "gear").astype(object)
    entry = rng.uniform(0, 8, N) * (rng.uniform(size=N) < 0.6)
    keep = x > entry
    x, e, entry = x[keep], e[keep], entry[keep]
    c = (x > 25.0).astype(int)
    x = np.minimum(x, 25.0)
    e[c == 1] = None

    model = ParametricCompetingRisks.fit(x, e, c=c, tl=entry)
    for cause, truth in (("bearing", [20, 2.5]), ("gear", [30, 1.3])):
        alone = Weibull.fit(x, c=np.where(e == cause, 0, 1), tl=entry)
        np.testing.assert_allclose(
            model.models[cause].params, alone.params, rtol=1e-10
        )
        np.testing.assert_allclose(
            model.models[cause].params, truth, rtol=0.06
        )
    df = pd.DataFrame({"x": x, "e": e, "c": c, "entry": entry})
    from_df = ParametricCompetingRisks.fit_from_df(
        df, x_col="x", e_col="e", c_col="c", tl_col="entry"
    )
    np.testing.assert_allclose(
        from_df.models["gear"].params, model.models["gear"].params
    )
    # A unit cannot fail before it is seen.
    with pytest.raises(ValueError):
        ParametricCompetingRisks.fit(x, e, c=c, tl=x + 1)


# --- Eliminating a cause; causes with few events (user-test findings) -----


def test_eliminating_a_cause_leaves_the_others_competing():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": Exponential.from_params([0.1]),
            "b": Exponential.from_params([0.3]),
            "c": Exponential.from_params([0.2]),
        }
    )
    t = np.array([0.5, 2.0, 7.0])
    left = model.eliminate("b")
    assert left.causes == ["a", "c"]
    np.testing.assert_allclose(left.sf(t), np.exp(-0.3 * t), rtol=1e-12)
    # CIF of a among a and c: 0.1 / 0.3 (1 - exp(-0.3 t)).
    np.testing.assert_allclose(
        left.cif(t, "a"), (1 - np.exp(-0.3 * t)) / 3, rtol=1e-8
    )
    only = model.eliminate("b", "c")
    np.testing.assert_allclose(only.sf(t), np.exp(-0.1 * t), rtol=1e-12)
    assert only.mean() == pytest.approx(10.0, rel=1e-6)
    with pytest.raises(ValueError, match="at least one"):
        model.eliminate()
    with pytest.raises(ValueError, match="every cause"):
        model.eliminate("a", "b", "c")
    with pytest.raises(ValueError, match="'d'"):
        model.eliminate("d")


def test_eliminating_a_cause_of_a_fit_keeps_its_bounds():
    x, e, c = _simulate(400, seed=5)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    left = model.eliminate(2)
    t = [10.0, 30.0]
    np.testing.assert_allclose(left.sf(t), model.sf(t, event=1))
    np.testing.assert_allclose(
        left.cb(t, on="sf"), model.cb(t, event=1, on="sf")
    )


def test_eliminating_a_cause_of_a_joint_fit_is_refused():
    x = [[2, 2], [2, 4], [4, 6], [5, 5], [6, 8], [7, 7], [8, 10], [9, 9]]
    e = ["a", "b", "a", "b", "a", "a", "b", None]
    c = [-1, 2, 2, 0, 2, 0, 2, 1]
    with pytest.warns(UserWarning, match="fewer than 10 events"):
        joint = ParametricCompetingRisks.fit(x, e, c=c, dist=Exponential)
    with pytest.raises(ValueError, match="correlated"):
        joint.eliminate("b")


def test_a_cause_with_few_events_is_warned_of_once_with_its_count():
    import warnings

    x, e, c = _simulate(400, seed=5)
    e = e.copy()
    # Keep 6 failures of cause 2; censor the rest of them.
    twos = np.flatnonzero(e == 2)
    e[twos[6:]] = None
    c = np.where(e == None, 1, 0)  # noqa: E711
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ParametricCompetingRisks.fit(x, e, c=c)
    few = [w for w in caught if "fewer than 10 events" in str(w.message)]
    assert len(few) == 1
    assert "(2: 6)" in str(few[0].message)
    assert "Exponential" in str(few[0].message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ParametricCompetingRisks.fit(*_simulate(400, seed=5))
    assert not [w for w in caught if "fewer than 10" in str(w.message)]


def test_standard_errors_used_as_a_value_say_to_call_it():
    x, e, c = _simulate(300, 4)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    with pytest.raises(TypeError, match=r"call it, standard_errors\(\)"):
        np.round(model.standard_errors, 4)
    with pytest.raises(TypeError, match=r"call it, covariance\(\)"):
        model.covariance[0]
    np.testing.assert_array_equal(
        model.standard_errors(), np.sqrt(np.diag(model.covariance()))
    )


def test_cif_of_one_time_is_a_numpy_scalar():
    # As every other function of the model (#2043): it was a Python float,
    # which has no .round, .shape or .item.
    x, e, c = _simulate(60, 1)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    for event in (1, 2, None):
        for t in (5.0, np.array(5.0), np.inf):
            assert type(model.cif(t, event)) is np.float64
        assert model.cif(5.0, event) == model.cif([5.0], event)[0]
    assert type(model.probability_of_cause(1)) is np.float64
    assert model.cif([[5.0, 6.0]], 1).shape == (1, 2)
    assert model.cif([], 1).shape == (0,)
