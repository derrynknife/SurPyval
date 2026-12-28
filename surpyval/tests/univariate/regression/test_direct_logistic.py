"""The regressions with linear log odds, solved by Newton's steps
(``regression/_direct_logistic``, docs/proofs/logistic_solved)."""

import copy
import pickle

import numpy as np
import pytest

import surpyval as sp
import surpyval.univariate.regression._direct_logistic as direct
import surpyval.univariate.regression._fit_skeleton as skeleton
from surpyval import Logistic, LogLogistic
from surpyval.univariate.parametric.distributions.loglogistic import (
    LogLogistic_,
)
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.univariate.regression._fit_skeleton import BaselineAtOriginError

LogLogisticPO = sp.PO(LogLogistic)
LogLogisticAFT = sp.AFT(LogLogistic)
MODELS = [LogLogisticPO, sp.LogisticPO, LogLogisticAFT]
ROWS = ["failures", "running", "looks", "mixed", "inspections"]
every_model = pytest.mark.parametrize(
    "model", MODELS, ids=["PO", "LogisticPO", "AFT"]
)


def sample(model, seed, rows="mixed", n=60, p=2):
    """Units whose log odds of failure are ``2.5 log(x / 10) + 0.5 sum(Z)``,
    or the same in the age."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    y = (rng.logistic(size=n) - Z @ np.full(p, 0.5)) / 2.5
    end, c = rng.normal(0.3, 0.6, n), np.zeros(n, dtype=int)
    if rows != "failures":
        c, y = (y > end).astype(int), np.minimum(y, end)
    if rows == "inspections":
        c, y = np.where(c == 1, 1, -1), end
    y = np.column_stack([y, y])
    if rows in ("looks", "mixed"):
        looked = (c == 0) & (rng.random(n) < (0.5 if rows == "mixed" else 2))
        first = rng.random(n) < 0.3
        y[looked & ~first] += [-0.2, 0.3]
        c[looked & ~first] = 2
        y[looked & first] += 0.4
        c[looked & first] = -1
    x = y if model is sp.LogisticPO else 10 * np.exp(y)
    return x, Z, c, rng.integers(1, 4, n)


def searched_for(monkeypatch, fit):
    with monkeypatch.context() as patch:
        patch.setattr(skeleton, "_without_a_search", lambda *_: None)
        return fit()


@every_model
@pytest.mark.parametrize("rows", ROWS)
def test_a_fit_is_what_the_search_found(model, rows, monkeypatch):
    for seed in range(3):
        x, Z, c, n = sample(model, seed, rows)

        def fit():
            return model.fit(x, Z, c=c, n=n)

        found, before = fit(), searched_for(monkeypatch, fit)
        assert found.optimizer == DIRECT and before.optimizer is None
        assert found.maximum == before.maximum == "verified"
        # (each names the theorem that its gap is from)
        assert found.maximum_check().theorem == (
            "proofs/logistic_solved: Theorem 4"
        )
        assert before.maximum_check().theorem == (
            "proofs/regressions: Theorem 5"
        )
        assert found.maximum_gap <= 1e-10
        assert found.neg_ll() <= before.neg_ll() + 1e-10
        np.testing.assert_allclose(
            found.params, before.params, rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            found.covariance(), before.covariance(), rtol=1e-3, atol=1e-8
        )


def by_autograd(monkeypatch, fit):
    """The same fit with the information from autograd."""
    keep = skeleton.keep_information

    def without(model, no_maximum, _, inv_trans, const, t, centring, *rest):
        data = model.data
        if centring is not None:
            data = skeleton.centred_copy(data, centring.center)
        fun = skeleton.make_objective(model.model, data, inv_trans, const)
        derivatives = skeleton.search_derivatives(fun, t)
        assert rest[-1] is not None
        keep(model, no_maximum, derivatives, inv_trans, const, t, centring)

    with monkeypatch.context() as patch:
        patch.setattr(skeleton, "keep_information", without)
        return fit()


@every_model
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("rows", ["mixed", "inspections"])
def test_the_information_is_that_of_the_likelihood(
    model, weighted, center, rows, monkeypatch
):
    """And what is read from it: standard errors, robust ones for weights and
    clusters, bounds, and a saved model."""
    x, Z, c, n = sample(model, 5, rows)
    Z = Z * [3.0, 0.2] + [1.0, -2.0]
    w = {"w": np.linspace(0.5, 2, len(x))} if weighted else {}

    def fit():
        return model.fit(x, Z, c=c, n=n, center=center, **w)

    own, auto = fit(), by_autograd(monkeypatch, fit)
    assert own.optimizer == DIRECT
    np.testing.assert_allclose(
        own._information[1], auto._information[1], rtol=1e-8, atol=1e-10
    )
    np.testing.assert_allclose(own.covariance(), auto.covariance(), rtol=1e-8)
    for name in list(own.distribution_param_map) + ["coef_0"]:
        np.testing.assert_allclose(
            own.param_cb(name), auto.param_cb(name), rtol=1e-8
        )
    saved = type(own).from_dict(own.to_dict())
    np.testing.assert_allclose(saved.covariance(), own.covariance(), rtol=1e-9)
    assert str(own.summary()) == str(auto.summary())


@every_model
def test_robust_standard_errors_and_clusters(model, monkeypatch):
    x, Z, c, n = sample(model, 4)

    def fit():
        return model.fit(x, Z, c=c, n=n)

    found, before = fit(), searched_for(monkeypatch, fit)
    for options in ({}, {"cluster": np.arange(len(x)) // 3}):
        own, other = (
            m.param_cb("coef_1", robust=True, **options)
            for m in (found, before)
        )
        np.testing.assert_allclose(own, other, rtol=1e-4)
        assert np.all(np.isfinite(own))


@pytest.mark.parametrize("unit", [1e-170, 1e250])
@pytest.mark.parametrize("model", [LogLogisticPO, LogLogisticAFT])
def test_a_variance_out_of_range_is_said(model, unit):
    """The variance of the scale is 0 or infinite in floating point."""
    x, Z, _, _ = sample(model, 3, "failures")
    fit = model.fit(x * unit, Z)
    assert fit.optimizer == DIRECT
    with pytest.warns(UserWarning, match="covariance"):
        assert np.all(np.isnan(fit.standard_errors()))


@every_model
def test_standard_errors_of_covariates_that_are_nearly_equal(model):
    """The covariance is worked out in the unknowns that the steps are taken
    in: turning the information round loses these."""
    x, Z, c, n = sample(model, 3)
    # (whole numbers, so that their differences are exact)
    Z = np.round(Z * 1024) / 1024
    plain = model.fit(x, Z, c=c, n=n)
    near = np.column_stack([Z[:, 0], Z[:, 0] + 2.0**-20 * Z[:, 1]])
    near = model.fit(x, near, c=c, n=n)
    assert near.optimizer == DIRECT
    found = near.standard_errors()
    np.testing.assert_allclose(found[:2], plain.standard_errors()[:2], 1e-6)
    np.testing.assert_allclose(
        found[3] * 2.0**-20, plain.standard_errors()[3], rtol=1e-6
    )
    # A copy keeps the covariance, and a saved model has it as it was given
    for other in (
        copy.deepcopy(near),
        pickle.loads(pickle.dumps(near)),
        type(near).from_dict(near.to_dict()),
    ):
        np.testing.assert_array_equal(other.standard_errors(), found)


@every_model
def test_covariates_far_large_and_small(model):
    x, Z, c, n = sample(model, 3)
    plain = model.fit(x, Z, c=c, n=n)
    moved = model.fit(x, Z * [1e6, 1e-6] + [3.0, 0.0], c=c, n=n)
    assert moved.optimizer == DIRECT
    assert moved.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-8)
    np.testing.assert_allclose(
        moved.params[2:] * [1e6, 1e-6], plain.params[2:], rtol=1e-7
    )
    np.testing.assert_allclose(
        moved.standard_errors()[2:] * [1e6, 1e-6],
        plain.standard_errors()[2:],
        rtol=1e-7,
    )


@every_model
@pytest.mark.parametrize("unit", [1e-9, 1e9])
def test_the_unit_of_time_changes_nothing(model, unit):
    x, Z, c, n = sample(model, 2)
    plain, other = (model.fit(x * u, Z, c=c, n=n) for u in (1.0, unit))
    assert other.optimizer == DIRECT
    to = [unit, unit] if model is sp.LogisticPO else [unit, 1.0]
    np.testing.assert_allclose(
        other.params, plain.params * [*to, 1, 1], rtol=1e-9
    )
    np.testing.assert_allclose(
        other.standard_errors(),
        plain.standard_errors() * [*to, 1, 1],
        rtol=1e-9,
    )


def test_an_accelerated_loglogistic_has_proportional_odds():
    """The same model in other words: the coefficients differ by the shape
    and the sign."""
    x, Z, c, n = sample(LogLogisticPO, 1)
    odds, lives = (m.fit(x, Z, c=c, n=n) for m in (MODELS[0], MODELS[2]))
    np.testing.assert_allclose(odds.params[:2], lives.params[:2], rtol=1e-9)
    np.testing.assert_allclose(
        odds.params[2:], -lives.params[1] * lives.params[2:], rtol=1e-9
    )
    assert odds.neg_ll() == pytest.approx(lives.neg_ll(), abs=1e-9)


@every_model
@pytest.mark.filterwarnings("ignore:.*covariate")
def test_a_covariate_that_the_others_say_already(model):
    x, Z, c, n = sample(model, 3)
    plain = model.fit(x, Z, c=c, n=n)
    twice = np.column_stack([Z, Z @ [1.0, 2.0]])
    found = model.fit(x, twice, c=c, n=n)
    assert found.optimizer == DIRECT
    assert np.isnan(found.params[4])
    missing = np.isnan(found.covariance())
    assert np.all(missing[4]) and np.all(missing[:, 4])
    assert not missing[:4, :4].any()
    np.testing.assert_allclose(found.params[:4], plain.params, rtol=1e-9)


@every_model
def test_weights_and_a_unit_running_at_the_start(model, monkeypatch):
    x, Z, c, _ = sample(model, 4, "running")
    x[0], c[0] = (x.min() - 1 if model is sp.LogisticPO else 0.0), 1
    w = np.random.default_rng(1).uniform(0.2, 3, len(x))

    def fit():
        return model.fit(x, Z, c=c, w=w)

    found, before = fit(), searched_for(monkeypatch, fit)
    assert found.optimizer == DIRECT
    assert found.neg_ll() <= before.neg_ll() + 1e-10
    np.testing.assert_allclose(
        found.params, before.params, rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        found.standard_errors(), before.standard_errors(), rtol=1e-3
    )


@pytest.mark.parametrize("model", [LogLogisticPO, sp.WeibullPH])
def test_ranges_from_0_say_that_a_unit_had_failed(model):
    x, Z, c, n = sample(LogLogisticPO, 6)
    from_0 = x.copy()
    from_0[c == -1, 0] = 0.0
    codes = np.where(c == -1, 2, c)
    fits = [
        model.fit(x, Z, c=c, n=n),
        model.fit(from_0, Z, c=codes, n=n),
    ]
    assert fits[0].optimizer == fits[1].optimizer == DIRECT
    np.testing.assert_allclose(fits[0].params, fits[1].params, rtol=1e-10)


@pytest.mark.parametrize(
    "options",
    [
        {"tl": 0.01},
        {"tr": 1000.0},
        {"fixed": {"beta": 2.0}},
        {"fixed": {"coef_0": 0.0}},
    ],
    ids=["entry", "end", "shape", "coefficient"],
)
def test_other_fits_are_searched_for(options):
    x, Z, c, n = sample(LogLogisticPO, 2, "running")
    fit = LogLogisticPO.fit(x, Z, c=c, n=n, **options)
    assert fit.optimizer is None
    assert np.all(np.isfinite(fit.params))


def test_other_families_are_searched_for():
    """An accelerated Logistic multiplies the age, and other proportional
    odds have no linear log odds."""
    x, Z, c, n = sample(LogLogisticPO, 2, "running")
    for model in (sp.AFT(Logistic), sp.LogNormalPO, sp.PH(LogLogistic)):
        assert model.fit(x, Z, c=c, n=n).optimizer is None


def test_a_law_of_the_users_own_is_searched_for(monkeypatch):
    class Mine(LogLogistic_):
        pass

    x, Z, c, n = sample(LogLogisticPO, 2, "running")
    assert sp.PO(Mine("Mine")).fit(x, Z, c=c, n=n).optimizer is None

    # A function of ours that is replaced: the likelihood is another one
    fitter = sp.PO(LogLogistic)
    whole = fitter.neg_ll
    monkeypatch.setattr(
        fitter, "neg_ll", lambda *a: whole(*a) + 0.1, raising=False
    )
    assert fitter.fit(x, Z, c=c, n=n).optimizer is None


@every_model
@pytest.mark.filterwarnings("ignore")
def test_a_coefficient_that_runs_off_never_passes_for_a_peak(model):
    """With no failure in one group its coefficient has no best value; nor
    where a covariate says who had failed when looked at."""
    x, Z, c, n = sample(model, 7, "running")
    group = (np.arange(len(x)) < 5).astype(float)[:, None]
    with pytest.raises(ValueError, match="[Nn]o finite maximum"):
        model.fit(x, group, c=np.where(group[:, 0] > 0, 1, c), n=n)
    c = np.where(Z[:, 0] > 0, 1, -1)
    with pytest.raises(ValueError, match="[Nn]o finite maximum"):
        model.fit(x[:, 1], Z, c=c, n=n)


def test_inspections_with_no_best_shape_are_not_solved():
    """The younger units had failed: the best shape would be below 0."""
    x, Z, _, n = sample(LogLogisticPO, 6, "inspections")
    rng = np.random.default_rng(3)
    c = np.where(np.log(x[:, 1] / 10) + rng.logistic(size=len(x)) > 0, 1, -1)
    data = sp.SurpyvalData(x[:, 1], c, n, group_and_sort=False)
    data.add_covariates(Z)
    assert direct.solve("Proportional Odds", LogLogistic, data) is None


def test_a_baseline_far_from_the_covariates_is_refused_as_before(monkeypatch):
    """The odds at covariates of 0 are out of range: with ``center=True`` it
    is not asked for, and the fit is that of the covariates near 0."""
    x, Z, c, n = sample(sp.LogisticPO, 5)
    far = Z + [1e4, 0.0]

    def said():
        with pytest.raises(BaselineAtOriginError, match="center=True") as e:
            sp.LogisticPO.fit(x, far, c=c, n=n)
        return str(e.value)

    assert said() == searched_for(monkeypatch, said)
    near, away = (
        sp.LogisticPO.fit(x, v, c=c, n=n, center=True) for v in (Z, far)
    )
    assert away.optimizer == DIRECT
    np.testing.assert_allclose(away.params, near.params, rtol=1e-9)


@every_model
def test_a_bootstrap_draws_the_same_refits(model, monkeypatch):
    x, Z, c, _ = sample(model, 8, "running", n=40)

    def bounds():
        with pytest.warns(UserWarning, match="bootstrap refits are few"):
            return model.fit(x, Z, c=c).param_cb(
                "coef_0", method="bootstrap", n_boot=20, random_state=1
            )

    np.testing.assert_allclose(
        bounds(), searched_for(monkeypatch, bounds), rtol=1e-4, atol=1e-5
    )


def test_a_model_with_other_parameters_is_not_the_fit():
    x, Z, c, n = sample(LogLogisticPO, 9)
    fit = LogLogisticPO.fit(x, Z, c=c, n=n)
    assert len(fit._information) == 2 and fit._solved_covariance is not None
    moved = fit.with_params(fit.params * 1.1)
    assert moved.optimizer is None and moved._solved_covariance is None
