"""The Weibull regression worked out by Newton's steps
(``regression/_direct_weibull``, docs/proofs/weibull_direct_regressions)."""

import copy
import pickle

import numpy as np
import pytest

import surpyval as sp
import surpyval.univariate.regression._direct_weibull as direct
import surpyval.univariate.regression._fit_skeleton as skeleton
from surpyval import Weibull
from surpyval.univariate.parametric.distributions.weibull import Weibull_

MODELS = [sp.WeibullPH, sp.WeibullAFT]
ROWS = ["failures", "running", "looks", "mixed"]


def sample(seed, rows="mixed", n=60, p=2, shape=1.7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    x = 10 * np.exp(-Z @ np.full(p, 0.4)) * rng.weibull(shape, n)
    c = np.zeros(n, dtype=int)
    if rows != "failures":
        end = rng.uniform(5, 30, n)
        c, x = (x > end).astype(int), np.minimum(x, end)
    x = np.column_stack([x, x])
    if rows in ("looks", "mixed"):
        looked = (c == 0) & (rng.random(n) < (0.5 if rows == "mixed" else 2))
        first = rng.random(n) < 0.3
        x[looked & ~first] *= [0.8, 1.3]
        c[looked & ~first] = 2
        x[looked & first] *= 1.4
        c[looked & first] = -1
    return x, Z, c, rng.integers(1, 4, n)


def searched_for(monkeypatch, fit):
    with monkeypatch.context() as patch:
        patch.setattr(skeleton, "_without_a_search", lambda *_: None)
        return fit()


@pytest.mark.parametrize("model", MODELS, ids=["PH", "AFT"])
@pytest.mark.parametrize("rows", ROWS)
def test_a_fit_is_what_the_search_found(model, rows, monkeypatch):
    for seed in range(4):
        x, Z, c, n = sample(seed, rows)

        def fit():
            return model.fit(x, Z, c=c, n=n)

        found, before = fit(), searched_for(monkeypatch, fit)
        assert found.optimizer == "direct" and before.optimizer is None
        assert found.maximum == before.maximum == "verified"
        # (each names the theorem that its gap is from)
        assert found.maximum_check().theorem == (
            "proofs/weibull_direct_regressions: Theorem 3"
        )
        assert before.maximum_check().theorem == (
            "proofs/regressions: Theorem 5"
        )
        assert found.maximum_gap <= 1e-10
        assert found.neg_ll() <= before.neg_ll() + 1e-10
        np.testing.assert_allclose(found.params, before.params, rtol=1e-4)
        np.testing.assert_allclose(
            found.covariance(), before.covariance(), rtol=1e-3, atol=1e-8
        )


def by_autograd(monkeypatch, fit):
    """The same fit with the information from autograd."""
    keep = skeleton.keep_information

    def without(model, no_maximum, _, inv_trans, const, t, centring, *rest):
        fun = skeleton.make_objective(
            model.model,
            (
                model.data
                if centring is None
                else skeleton.centred_copy(model.data, centring.center)
            ),
            inv_trans,
            const,
        )
        derivatives = skeleton.search_derivatives(fun, t)
        assert rest[-1] is not None
        keep(model, no_maximum, derivatives, inv_trans, const, t, centring)

    with monkeypatch.context() as patch:
        patch.setattr(skeleton, "keep_information", without)
        return fit()


@pytest.mark.parametrize("model", MODELS, ids=["PH", "AFT"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("center", [False, True])
def test_the_information_is_that_of_the_likelihood(
    model, weighted, center, monkeypatch
):
    """And what is read from it: standard errors, robust ones for weights,
    bounds, the test of the coefficients, and a saved model."""
    x, Z, c, n = sample(5)
    Z = Z * [3.0, 0.2] + [1.0, -2.0]
    w = {"w": np.linspace(0.5, 2, len(x))} if weighted else {}

    def fit():
        return model.fit(x, Z, c=c, n=n, center=center, **w)

    own, auto = fit(), by_autograd(monkeypatch, fit)
    np.testing.assert_allclose(
        own._information[1], auto._information[1], rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(own.covariance(), auto.covariance(), rtol=1e-8)
    for name in ("alpha", "beta", "coef_0"):
        np.testing.assert_allclose(
            own.param_cb(name), auto.param_cb(name), rtol=1e-9
        )
    if not weighted:
        np.testing.assert_allclose(
            own.param_cb("coef_0", method="lr"),
            auto.param_cb("coef_0", method="lr"),
            rtol=1e-6,
        )
    saved = type(own).from_dict(own.to_dict())
    np.testing.assert_allclose(saved.covariance(), own.covariance(), rtol=1e-9)
    assert str(own.summary()) == str(auto.summary())


def test_standard_errors_of_covariates_that_are_nearly_equal():
    """The covariance is worked out in the unknowns that the steps are taken
    in. Turning the information round loses these: a covariate that is
    another and 1e-6 of a third has, times 1e-6, the third's coefficient."""
    x, Z, c, n = sample(3)
    # (whole numbers, so that their differences are exact)
    Z = np.round(Z * 1024) / 1024
    plain = sp.WeibullPH.fit(x, Z, c=c, n=n)
    near = np.column_stack([Z[:, 0], Z[:, 0] + 2.0**-20 * Z[:, 1]])
    near = sp.WeibullPH.fit(x, near, c=c, n=n)
    assert near.optimizer == "direct"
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


@pytest.mark.parametrize("unit", [1e-170, 1e250])
def test_a_variance_out_of_range_is_said(unit):
    """The variance of the scale is 0 or infinite in floating point."""
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(30, 1))
    x = 10 * rng.weibull(1.5, 30) * np.exp(-0.4 * Z[:, 0])
    model = sp.WeibullPH.fit(x * unit, Z)
    assert model.optimizer == "direct"
    with pytest.warns(UserWarning, match="covariance"):
        assert np.all(np.isnan(model.standard_errors()))


def _pieces(seed, rows="mixed"):
    """The units as they are looked at, and the best place."""
    x, Z, c, n = sample(seed, rows)
    data = sp.SurpyvalData(x, c, n, group_and_sort=False)
    data.add_covariates(Z)
    kept = {}
    descend = direct._descend

    def keep(units, at):
        found = descend(units, at)
        kept.update(units=units, at=found[0], value=found[1])
        return found

    direct._descend = keep
    try:
        assert direct.solve("Proportional Hazard", Weibull, data) is not None
    finally:
        direct._descend = descend
    return kept["units"], kept["at"], kept["value"]


@pytest.mark.parametrize("rows", ROWS)
def test_the_slopes_are_those_of_the_value(rows):
    units, best, _ = _pieces(1, rows)
    at = best + 0.1
    look = direct._look(units, at)
    slope = direct._slope(units, look, at[0])
    H = direct._matrix(units, look, at[0])
    step = 1e-5
    for j, along in enumerate(np.eye(len(at)) * step):
        up, down = at + along, at - along
        above, below = direct._look(units, up), direct._look(units, down)
        rise = (above.value - below.value) / (2 * step)
        assert rise == pytest.approx(slope[j], rel=1e-6, abs=1e-5)
        bend = direct._slope(units, above, up[0])
        bend = (bend - direct._slope(units, below, down[0])) / (2 * step)
        np.testing.assert_allclose(bend, H[j], rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("rows", ROWS)
def test_one_look_says_how_far_off_the_best_is(rows):
    """Theorem 3, from places near and far."""
    rng = np.random.default_rng(5)
    said = 0
    for seed in range(3):
        units, best, value = _pieces(seed, rows)
        for size in (1e-4, 1e-3, 1e-2, 0.05, 0.2):
            for _ in range(20):
                at = best + size * rng.normal(size=len(best))
                if at[0] <= 0:
                    continue
                look = direct._look(units, at)
                slope = direct._slope(units, look, at[0])
                half = direct._half(direct._matrix(units, look, at[0]))
                gap = direct._short_by(units, look, at, slope, half)
                if gap is None:
                    continue
                said += 1
                off = look.value - value
                assert off <= gap * (1 + 1e-9) + 1e-11
                if size < 1e-3 and rows in ("failures", "running"):
                    # (and is no more than it has to be)
                    assert gap <= 1.01 * off + 1e-11
    assert said > 100


def test_the_bend_of_a_unit_that_failed_by_an_age():
    """Lemma 1: the third slope is between ``-z`` and 1 times the second."""
    v = np.linspace(-9, 3.5, 2001)
    z = np.exp(v)
    share = z / np.expm1(z)
    second = share * direct._bend(z, share)
    assert np.all(second > 0)
    ratio = np.gradient(np.log(second), v)[1:-1]
    assert np.all(ratio <= 1 + 1e-4)
    assert np.all(ratio >= -z[1:-1] * (1 + 1e-4) - 1e-4)


@pytest.mark.parametrize("model", MODELS, ids=["PH", "AFT"])
def test_covariates_far_large_and_nearly_equal(model):
    x, Z, c, n = sample(3)
    plain = model.fit(x, Z, c=c, n=n)
    moved = model.fit(x, Z * [1e6, 1e-6] + [3.0, 0.0], c=c, n=n)
    assert moved.optimizer == "direct"
    assert moved.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-8)
    np.testing.assert_allclose(
        moved.params[2:] * [1e6, 1e-6], plain.params[2:], rtol=1e-7
    )
    near = np.column_stack([Z[:, 0], Z[:, 0] + 1e-6 * Z[:, 1]])
    near = model.fit(x, near, c=c, n=n)
    assert near.optimizer == "direct"
    assert near.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-7)


@pytest.mark.parametrize("model", MODELS, ids=["PH", "AFT"])
@pytest.mark.filterwarnings("ignore:.*covariate")
def test_a_covariate_that_the_others_say_already(model):
    x, Z, c, n = sample(3)
    plain = model.fit(x, Z, c=c, n=n)
    twice = np.column_stack([Z, Z @ [1.0, 2.0]])
    found = model.fit(x, twice, c=c, n=n)
    assert found.optimizer == "direct"
    assert np.isnan(found.params[4])
    missing = np.isnan(found.covariance())
    assert np.all(missing[4]) and np.all(missing[:, 4])
    assert not missing[:4, :4].any()
    np.testing.assert_allclose(found.params[:4], plain.params, rtol=1e-9)


@pytest.mark.parametrize("model", MODELS, ids=["PH", "AFT"])
def test_weights_and_a_unit_running_at_the_start(model, monkeypatch):
    x, Z, c, _ = sample(4, "running")
    x[0], c[0] = 0.0, 1
    w = np.random.default_rng(1).uniform(0.2, 3, len(x))

    def fit():
        return model.fit(x, Z, c=c, w=w)

    found, before = fit(), searched_for(monkeypatch, fit)
    assert found.optimizer == "direct"
    assert found.neg_ll() == pytest.approx(before.neg_ll(), abs=1e-7)
    np.testing.assert_allclose(found.params, before.params, rtol=1e-4)
    np.testing.assert_allclose(
        found.standard_errors(), before.standard_errors(), rtol=1e-3
    )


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
    x, Z, c, n = sample(2)
    if "tl" in options:
        x, Z, c, n = (v[c >= 0] for v in (x, Z, c, n))
    fit = sp.WeibullPH.fit(x, Z, c=c, n=n, **options)
    assert fit.optimizer is None
    assert np.all(np.isfinite(fit.params))


def test_other_families_are_searched_for():
    x, Z, c, n = sample(2, "running")
    for model in (sp.LogNormalAFT, sp.ExponentialPH):
        assert model.fit(x, Z, c=c, n=n).optimizer is None


def test_a_law_of_the_users_own_is_searched_for(monkeypatch):
    class Mine(Weibull_):
        pass

    x, Z, c, n = sample(2, "running")
    mine = sp.PH(Mine("Mine")).fit(x, Z, c=c, n=n)
    assert mine.optimizer is None

    # A function of ours that is replaced: the likelihood is another one
    fitter = sp.PH(Weibull)
    whole = fitter.neg_ll
    monkeypatch.setattr(
        fitter, "neg_ll", lambda *a: whole(*a) + 0.1, raising=False
    )
    assert fitter.fit(x, Z, c=c, n=n).optimizer is None


def test_a_likelihood_that_is_not_finite_there_is_searched_for():
    """The family's own functions overflow at the best place: the fit is not
    refused for it."""
    x = [5.414904391518898, 2.9227211786776595, 13.01592071998769]
    x += [5.728697177906962, 4.491333104484747, 3.4003165602213103]
    x += [12.898066012082769, 11.47725606955346]
    Z = [-0.011140743618742269, 0.023255815945235205, -0.0026576248871232225]
    Z += [-0.00229871829866726, -0.00371139746571155, 0.00026887280173282154]
    Z += [-0.002552687379752684, -0.005687338107598999]
    n = [100, 10000, 100000, 1, 10, 1, 10, 10]
    with pytest.warns(UserWarning):
        fit = sp.WeibullAFT.fit(x, Z, n=n)
    assert fit.maximum == "unverified" and fit.optimizer is None


def _numbers_out_of_range(case):
    rng = np.random.default_rng(0)
    if case == "looks":  # (the ratio of the first unit's two ages)
        data = sp.SurpyvalData(xl=[1e-200, 1, 2, 3], xr=[1e200, 2, 3, 5])
        data.add_covariates([[0.0], [1], [0], [1]])
        return data
    data = sp.SurpyvalData(10 * rng.weibull(2, 30))
    data.add_covariates(np.full((30, 1), 1e307) * rng.uniform(5, 9, (30, 1)))
    return data


@pytest.mark.parametrize("case", ["looks", "covariates"])
def test_numbers_whose_sums_are_out_of_range_are_left_to_the_search(case):
    """Covariates so large ended in a ``LinAlgError`` of the straight line
    that the steps start from."""
    data = _numbers_out_of_range(case)
    assert direct.solve("Proportional Hazard", Weibull, data) is None


def test_looks_alone_are_searched_for():
    """Units that had failed or not by one age each: the best shape can be
    0, which Theorem 2 leaves out."""
    x, Z, c, n = sample(6)
    c = np.where(c == 1, 1, -1)
    fit = sp.WeibullPH.fit(x[:, 1], Z, c=c, n=n)
    assert fit.optimizer is None


@pytest.mark.filterwarnings("ignore")
def test_a_coefficient_that_runs_off_never_passes_for_a_peak():
    """With no failure in one group its coefficient has no best value."""
    x, _, c, n = sample(7, "running")
    Z = (np.arange(len(x)) < 5).astype(float)[:, None]
    c = np.where(Z[:, 0] > 0, 1, c)
    data = sp.SurpyvalData(x, c, n, group_and_sort=False)
    data.add_covariates(Z)
    assert direct.solve("Proportional Hazard", Weibull, data) is None
    with pytest.raises(ValueError, match="[Nn]o finite maximum"):
        sp.WeibullPH.fit(x, Z, c=c, n=n)


def test_a_bootstrap_draws_the_same_refits(monkeypatch):
    x, Z, c, _ = sample(8, "running", n=40)

    def bounds():
        model = sp.WeibullAFT.fit(x, Z, c=c)
        return model.param_cb(
            "beta", method="bootstrap", n_boot=20, random_state=1
        )

    np.testing.assert_allclose(
        bounds(), searched_for(monkeypatch, bounds), rtol=1e-4
    )


def test_a_model_with_other_parameters_is_not_the_fit():
    x, Z, c, n = sample(9)
    fit = sp.WeibullPH.fit(x, Z, c=c, n=n)
    assert len(fit._information) == 2 and fit._solved_covariance is not None
    moved = fit.with_params(fit.params * 1.1)
    assert moved.optimizer is None and moved._solved_covariance is None
