"""Mixture-cure fits proven by what is proven of a distribution with a limited
share, and those whose best share is 1 (``distributional._by_univariate``)."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy.optimize import OptimizeResult, minimize
from scipy.stats import chi2

import surpyval as surv
from surpyval.univariate.regression.distributional import (
    _by_univariate,
    mixture_cure,
)


def _lives(seed, n=60, cured=0.35, follow_up=16.0):
    rng = np.random.default_rng(seed)
    Z = (rng.random(n) < 0.5).astype(float)
    t = rng.weibull(2.0, n) * 6 * np.exp(0.4 * Z)
    t = np.where(rng.random(n) < cured, np.inf, t)
    return np.minimum(t, follow_up), (t > follow_up).astype(int), Z[:, None]


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma"]
)
@pytest.mark.parametrize("censored", ["running", "any"])
def test_a_cure_model_without_covariates_is_the_limited_share(name, censored):
    if name == "Gamma" and censored == "any":
        pytest.skip("not proven")
    x, c, Z = _lives(3)
    if censored == "any":
        c = np.where((c == 0) & (np.arange(x.size) % 5 == 0), -1, c)
    dist = getattr(surv, name)
    plain = dist.fit(x, c=c, lfp=True)
    model = surv.MixtureCure(dist, covariates={}).fit(x, Z, c=c)
    assert plain.maximum == model.maximum == "verified"
    assert model.maximum_gap <= 1e-6
    np.testing.assert_allclose(
        model.params, [*plain.params, plain.lfp_p], rtol=1e-3
    )
    assert model.log_likelihood == pytest.approx(
        plain.log_likelihood, abs=2e-6
    )


def _bound(dist, covariates):
    """The fitter bound to its covariates, by a fit that it has."""
    x, c, Z = _lives(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return surv.MixtureCure(dist, covariates=covariates).fit(x, Z, c=c)


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "Exponential", "Gamma"]
)
@pytest.mark.parametrize("follow_up", [40.0, 6.0])
def test_the_best_share_is_1(name, follow_up):
    dist = getattr(surv, name)
    life = {"LogNormal": "mu", "Gamma": "beta"}.get(
        name, dist.parameter_names[0]
    )
    bound = _bound(dist, {life: [0]}).model
    proven = 0
    for seed in range(8):
        x, c, Z = _lives(seed, 60, 0.0, follow_up)
        data = surv.SurpyvalData(x, c, group_and_sort=False)
        data.add_covariates(Z)
        k = len(dist.parameter_names)
        start = np.r_[dist.fit(x, c=c).params, 0.999, 0.0]
        found = _by_univariate.best_at_one(bound, data, {}, start)
        if found is None:
            continue
        proven += 1
        assert found.short_by <= 1e-6
        at_1 = np.insert(found.params, k, 1.0)
        with np.errstate(all="ignore"):
            top = -float(bound.neg_ll(data, *at_1))

        # No share below 1 is better, with the life at its best
        def neg_ll(u, x=x, data=data, found=found):
            params = found.params + u[:-1] * (1 + np.abs(found.params))
            share = 1.0 / (1.0 + np.exp(-u[-1]))
            with np.errstate(all="ignore"):
                value = float(bound.neg_ll(data, *np.insert(params, k, share)))
            return value if np.isfinite(value) else 1e10

        for logit in (0.5, 4.0):
            start = np.r_[np.zeros(k + 1), logit]
            other = minimize(neg_ll, start, method="Nelder-Mead")
            assert -other.fun <= top + found.short_by + 1e-9
        # The fit is that one
        with pytest.warns(UserWarning, match="'lfp_p' is 1, the end of its"):
            model = surv.MixtureCure(dist, covariates={life: [0]}).fit(
                x, Z, c=c
            )
        assert model.maximum == "verified"
        assert model.maximum_gap <= 1e-6
        assert model.params[k] == 1.0
        assert abs(-model._neg_ll - top) <= 1e-6
    # Some are (a Weibull's follow-up in each group is open)
    assert proven or (name, follow_up) == ("Weibull", 6.0)


def test_nothing_is_said_of_a_share_that_can_be_below_1():
    x, c, Z = _lives(3)
    model = _bound(surv.Weibull, {"alpha": [0]})
    data = surv.SurpyvalData(x, c, group_and_sort=False)
    data.add_covariates(Z)
    found = _by_univariate.best_at_one(model.model, data, {}, model.params)
    assert found is None
    # Nor of one with covariates, whose coefficients would be infinite
    other = _bound(surv.Weibull, {"alpha": [0], "lfp_p": [0]})
    x, c, Z = _lives(1, 40, 0.0, 40.0)
    data = surv.SurpyvalData(x, c, group_and_sort=False)
    data.add_covariates(Z)
    assert (
        _by_univariate.best_at_one(other.model, data, {}, other.params) is None
    )


@pytest.fixture(scope="module")
def at_one():
    """A fit whose best share is 1, with units still running."""
    x, c, Z = _lives(7, 80, 0.0, 6.0)
    fitter = surv.MixtureCure(surv.LogNormal, covariates={"mu": [0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z, c=c)
    assert c.sum() > 10 and model.params[2] == 1.0
    return model, surv.LogNormalAFT.fit(x, Z, c=c), fitter, (x, c, Z)


def test_a_share_of_1_is_the_life_alone(at_one):
    model, life, _, _ = at_one
    assert model._neg_ll == pytest.approx(life._neg_ll, abs=1e-6)
    kept = [0, 1, 3]
    np.testing.assert_allclose(model.params[:2], life.params[:2], rtol=1e-3)
    # The others' uncertainty is that with the share known
    errors = model.standard_errors()
    assert np.isnan(errors[2])
    np.testing.assert_allclose(errors[kept], life.standard_errors(), rtol=2e-3)
    at = [5.0], [[1.0]]
    np.testing.assert_allclose(
        model.quantile_cb([0.1], Z=at[1]),
        life.quantile_cb([0.1], Z=at[1]),
        rtol=5e-3,
    )
    assert np.all(np.isfinite(model.cb(at[0], Z=at[1], on="sf")))
    assert model.cure_probability(at[1]) == 0.0


def test_the_bounds_on_a_share_of_1(at_one):
    model, _, _, (x, c, Z) = at_one
    for bound, size in (("two-sided", 2), ("lower", 1)):
        with pytest.warns(RuntimeWarning, match="1, is the end of its range"):
            wald = model.param_cb("lfp_p", bound=bound)
        assert wald.shape == (size,) and np.all(np.isnan(wald))
    with pytest.warns(RuntimeWarning, match="method='lr'"):
        assert np.isnan(model.param_cb("lfp_p", Z=[[1.0]])).all()
    low, high = model.param_cb("lfp_p", method="lr")
    assert high == 1.0 and 0.2 < low < 1.0
    # The best fit with the share held at the end is as unlikely as asked
    held = surv.MixtureCure(surv.LogNormal, covariates={"mu": [0]}).fit(
        x, Z, c=c, fixed={"lfp_p": low}
    )
    drop = 2 * (held._neg_ll - model._neg_ll)
    assert drop == pytest.approx(chi2.ppf(0.95, 1), abs=1e-2)
    np.testing.assert_allclose(
        model.param_cb("lfp_p", Z=[[1.0]], method="lr")[0], [low, high]
    )


def test_a_share_of_1_is_restored_and_refitted(at_one):
    model, _, fitter, (x, c, Z) = at_one
    again = surv.from_dict(model.to_dict())
    np.testing.assert_array_equal(
        again.standard_errors(), model.standard_errors()
    )
    with pytest.warns(RuntimeWarning, match="the end of its range"):
        assert np.isnan(again.param_cb("lfp_p")).all()
    # A search can start from it
    with pytest.warns(UserWarning, match="'lfp_p' is 1"):
        warm = fitter.fit(x, Z, c=c, init=model.params)
    assert warm.maximum == model.maximum
    np.testing.assert_allclose(warm.params, model.params, rtol=1e-4)
    # and so refits do: that a share is 1 counts as a value of it
    low, high = model.param_cb(
        "lfp_p", method="bootstrap", n_boot=20, random_state=1
    )
    assert 0 < low <= high == 1.0


@pytest.mark.parametrize("entry", [False, True])
def test_a_share_of_1_not_proven(entry):
    """With late entry or units failed by an age the best fit with a share of
    1 is not proven to be the highest, and is given all the same."""
    x, c, Z = _lives(1, 60, 0.0, 40.0)
    more = {"tl": np.where(x > 2, 0.5, 0.0)} if entry else {}
    if not entry:
        c[:4] = -1
    fitter = surv.MixtureCure(surv.Weibull, covariates={"alpha": [0]})
    with pytest.warns(UserWarning, match="'lfp_p' is 1, the end of its"):
        model = fitter.fit(x, Z, c=c, **more)
    assert model.maximum == "not proven" and model.maximum_gap is None
    assert model.params[2] == 1.0
    held = fitter.fit(x, Z, c=c, fixed={"lfp_p": 1.0}, **more)
    assert model._neg_ll == pytest.approx(held._neg_ll, abs=1e-6)
    assert np.all(np.isfinite(model.param_cb("alpha")))


def test_a_life_partly_held_is_not_said_to_be_proven():
    x, c, Z = _lives(1, 60, 0.0, 40.0)
    fitter = surv.MixtureCure(surv.Weibull, covariates={"alpha": [0]})
    for held in ({"beta": 1.5}, {"alpha_coef_0": 0.3}):
        with pytest.warns(UserWarning, match="'lfp_p' is 1"):
            model = fitter.fit(x, Z, c=c, fixed=held)
        assert model.maximum == "not proven" and model.params[2] == 1.0


def test_a_share_of_1_is_proven_only_of_the_theorems_likelihood():
    """Of a life with no coefficient held at a value, without a window or a
    penalty: the best is still given, and is not said to be proven."""
    x, c, Z = _lives(1, 60, 0.0, 40.0)
    for dist, life in (
        (surv.Exponential, "failure_rate"),
        (surv.LogNormal, "mu"),
    ):
        fitter = surv.MixtureCure(dist, covariates={life: [0]})
        k = len(dist.parameter_names)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = fitter.fit(x, Z, c=c)
            others = [
                fitter.fit(x, Z, c=c, fixed={f"{life}_coef_0": 5.0}),
                fitter.fit(x, Z, c=c, tr=np.full(x.size, 90.0)),
                fitter.fit(x, Z, c=c, penalizer=1.0),
            ]
        assert plain.maximum == "verified"
        for model in others:
            assert model.maximum != "verified" and model.maximum_gap is None
        data = surv.SurpyvalData(x, c, group_and_sort=False)
        data.add_covariates(Z)
        for held in ({f"{life}_coef_0": 5.0}, {dist.parameter_names[0]: 1.0}):
            found = _by_univariate.best_at_one(
                plain.model, data, held, np.r_[plain.params[: k + 1], 0.0]
            )
            assert found is None


#: Data with several peaks: the age, whether it still ran, and the groups
#: (one unit in each in turn). A search from one start missed the higher.
_PEAKS = {
    "LogNormal": (
        [0.124, 1.467, 5.277, 4.033, 5.277, 5.277, 5.277, 5.277, 5.277],
        2,
    ),
    "Gamma": (
        [12.153, 16.846, 7.321, 16.846, 6.434, 16.846, 1.51, 2.556]
        + [2.458, 16.846, 9.284, 3.439, 5.468, 16.846, 6.349],
        2,
    ),
    "LogLogistic": (
        [6.506, 10.776, 10.776, 5.863, 10.776, 10.776, 9.686]
        + [2.69, 10.776, 10.776, 7.198, 4.883, 3.356, 10.776],
        3,
    ),
}


@pytest.mark.parametrize("name", _PEAKS)
def test_a_share_of_1_and_one_below_it_are_compared(name):
    """Whichever is the likelier is the fit."""
    ages, groups = _PEAKS[name]
    x = np.array(ages)
    c, of = (x == x.max()).astype(int), np.arange(x.size) % groups
    Z = np.column_stack([of == k for k in range(1, groups)]).astype(float)
    dist = getattr(surv, name)
    life = {"LogNormal": "mu", "Gamma": "beta"}.get(name, "alpha")
    fitter = surv.MixtureCure(dist, covariates={life: list(range(groups - 1))})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z, c=c)
        for share in (0.3, 0.5, 0.7, 1.0):
            held = fitter.fit(x, Z, c=c, fixed={"lfp_p": share})
            assert model._neg_ll <= held._neg_ll + 1e-5


def test_the_warning_says_no_more_than_is_known():
    x, c, Z = _lives(1, 60, 0.0, 40.0)
    fitter = surv.MixtureCure(surv.Weibull, covariates={"alpha": [0]})
    with pytest.warns(UserWarning, match="no share below 1 is more likely"):
        assert fitter.fit(x, Z, c=c).maximum == "verified"
    with pytest.warns(UserWarning, match="it is not proven that none") as said:
        model = fitter.fit(x, Z, c=c, fixed={"beta": 1.5})
    assert model.maximum == "not proven" and model.params[2] == 1.0
    assert "show no units that never fail" not in str(said[0].message)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_share_of_1_is_proven_in_any_unit(unit):
    rng = np.random.default_rng(3)
    t = rng.gamma(2.5, 4, 40)
    x, c = np.minimum(t, 9.0), (t > 9).astype(int)
    with pytest.warns(UserWarning, match="no share below 1 is more likely"):
        model = surv.MixtureCure(surv.Gamma).fit(
            x * unit, np.zeros((40, 0)), c=c
        )
    assert model.maximum == "verified" and model.params[2] == 1.0
    np.testing.assert_allclose(
        model.params[:2] * [1.0, unit], [1.971889, 0.1721189], rtol=1e-5
    )


def test_a_life_a_little_off_its_best_is_proven_to_be_that_much_short():
    """What the proof says of it is no less than what it is short of."""
    bound = _bound(surv.LogNormal, {"mu": [0]}).model
    life = _by_univariate._Life(bound, {})
    checked = 0
    for seed in range(8):
        x, c, Z = _lives(seed, 60, 0.0, 6.0)
        data = surv.SurpyvalData(x, c, group_and_sort=False)
        data.add_covariates(Z)
        start = np.r_[surv.LogNormal.fit(x, c=c).params, 0.0]
        best = _by_univariate._best_life(life, data, start).params
        if _by_univariate._short_in_each(life, data, best) is None:
            continue
        for off in (1e-5, 1e-4):
            near = best * [1.0, 1 + off, 1.0]
            lost = float(life.neg_ll(data, near) - life.neg_ll(data, best))
            other = _by_univariate._short_in_each(life, data, near)
            assert lost > 1e-10
            if other is not None:
                checked += 1
                assert other.short_by >= lost - 1e-11
    assert checked


def test_a_search_beside_1_has_to_end_at_a_minimum(monkeypatch):
    def fun(v):
        return anp.sum((v[1:] - 2.0) ** 2) + 1e-9 * v[0]

    at = np.array([40.0, 0.0, 5.0])
    found = mixture_cure._best_beside(fun, at, 0, 36.0)
    np.testing.assert_allclose(found, [40.0, 2.0, 2.0], atol=1e-6)
    # One that stopped short, and one with nothing to end at
    stopped = OptimizeResult(x=np.array([2.0, 2.1]), fun=0.01, success=True)
    with monkeypatch.context() as patched:
        patched.setattr(mixture_cure, "optimise_ph", lambda *a, **k: stopped)
        for steep in (1.0, 1e6):
            # (the second with little way left, and much to gain)
            stopped.x = np.array([2.0, 2.0 + 0.1 / steep**0.2])
            assert (
                mixture_cure._best_beside(
                    lambda v, k=steep: k * fun(v), at, 0, 36.0
                )
                is None
            )
    assert (
        mixture_cure._best_beside(lambda v: anp.sum(anp.exp(-v)), at, 0, 36.0)
        is None
    )


def test_1_is_not_taken_where_a_little_below_it_is_better():
    """Whatever the search ended at: here at a point far worse than either."""
    x, c, Z = _lives(3, 200, 0.12, 40.0)
    fitter = surv.MixtureCure(surv.LogLogistic, covariates={"alpha": [0]})
    seen = []
    whole = mixture_cure.MixtureCureFitter._at_an_end

    def worse(self, fun, verdict, data, held, space):
        res = OptimizeResult(verdict.res)
        res.fun = float(res.fun) + 1e3
        seen.append(
            whole(self, fun, verdict._replace(res=res), data, held, space)
        )
        return None

    with pytest.MonkeyPatch.context() as patched, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patched.setattr(mixture_cure.MixtureCureFitter, "_at_an_end", worse)
        model = fitter.fit(x, Z, c=c)
    assert 0.7 < model.params[2] < 0.98
    assert seen == [None]


def test_nothing_is_claimed_at_1_of_units_each_looked_at_once():
    """Their likelihood is nearly level far away, so a search beside a share
    of 1 says too little: the fit is not said to have reached a maximum."""
    rng = np.random.default_rng(1)
    n = 60
    Z = (rng.random(n) < 0.5).astype(float)
    t = rng.weibull(2.0, n) * 6 * np.exp(0.4 * Z)
    look = rng.choice([2.0, 5.0, 8.0, 12.0, 16.0], n)
    fitter = surv.MixtureCure(
        surv.Exponential, covariates={"failure_rate": [0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(look, Z[:, None], c=np.where(t <= look, -1, 1))
    assert model.params[1] > 0.999
    assert model.maximum == "unverified"
    assert model.maximum_gap is None


def test_a_proven_point_is_taken_only_where_none_is_better():
    """A proof whose point is worse than the search's is of no use: neither
    the point nor what it claims is taken."""
    x, c, Z = _lives(0, 60, 0.0, 40.0)
    fitter = surv.MixtureCure(surv.Weibull, covariates={"alpha": [0]})
    whole = _by_univariate.best_at_one
    seen = []

    def off(*args):
        proof = whole(*args)
        seen.append(proof)
        return proof._replace(params=proof.params * 1.1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best = fitter.fit(x, Z, c=c)
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_by_univariate, "best_at_one", off)
            model = fitter.fit(x, Z, c=c)
    assert seen and best.maximum == "verified"
    assert model.maximum != "verified" and model.maximum_gap is None
    assert model.params[2] == 1.0
    assert model.log_likelihood == pytest.approx(best.log_likelihood, abs=1e-6)
