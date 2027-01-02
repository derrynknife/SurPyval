"""The likelihood-ratio bounds solved directly of regressions with a parameter
held, of the laws of one shape, and of those with covariates on the place of a
``Distributional`` (docs/proofs/direct_lr_bounds, "Parameters that are held"):
against the searches, and against 50 digits."""

import numpy as np
import pytest

import surpyval as surv
from surpyval import AcceleratedLife, Distributional, life_models
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate import _direct_lr as direct
from surpyval.univariate.regression._likelihood_ratio import lr_search

mp = pytest.importorskip("mpmath")

LAWS = {
    "ExponentialPH": surv.ExponentialPH,
    "RayleighPH": surv.PH(surv.Rayleigh),
    "ExponentialAFT": surv.AFT(surv.Exponential),
    "RayleighAFT": surv.AFT(surv.Rayleigh),
    "Exponential Power": AcceleratedLife(surv.Exponential, life_models.Power),
    "Exponential Eyring": AcceleratedLife(
        surv.Exponential, life_models.Eyring
    ),
    "WeibullPH": surv.WeibullPH,
    "LogNormalAFT": surv.LogNormalAFT,
    "GumbelPH": surv.GumbelPH,
    "LogisticPO": surv.LogisticPO,
    "Normal Linear": AcceleratedLife(surv.Normal, life_models.Linear),
    **{
        f"{name} by its place": Distributional(
            getattr(surv, name),
            covariates={getattr(surv, name).parameter_names[0]: [0]},
        )
        for name in ("Normal", "Logistic", "GumbelLEV", "Weibull", "Rayleigh")
    },
}


def _fit(name, fixed=None, far=0.0):
    """Units of every kind, with counts."""
    rng = np.random.default_rng(5)
    Z = rng.choice([1.0, 1.5, 2.5], (32, 1))
    x = 20 * rng.weibull(2.5, 32) / Z[:, 0] ** 0.5 + 1.0
    x = np.column_stack([x, x])
    c = np.arange(32) % 4 - 1
    x[c == 2] += [-0.5, 3.0]
    n = 1 + np.arange(32) % 3
    return LAWS[name].fit(x, Z=Z + far, c=c, n=n, fixed=fixed)


def _names(model, fixed=None):
    idle = {model.life_parameter} if hasattr(model, "life_parameter") else {}
    names = [name for name in model.parameter_names if name not in idle]
    return [name for name in names if name not in (fixed or {})]


def _near(model, name):
    """A value of the parameter that is not its best."""
    return round(
        1.15 * dict(zip(model.parameter_names, model.params))[name], 3
    )


def _the_same(monkeypatch, name, fixed):
    model = _fit(name, fixed)
    assert lr_search(model, True).solved() is not None
    asks = {
        "sf": lambda m: m.cb([6.0, 14.0], [[2.0]], on="sf", method="lr"),
        "quantile": lambda m: m.quantile_cb([0.2], [[2.0]], method="lr"),
    }
    for each in _names(model, fixed):
        asks[each] = lambda m, each=each: m.param_cb(each, method="lr")
    for what, ask in asks.items():
        with monkeypatch.context() as patch:
            patch.setattr(direct, "_LEAST_CRIT", np.inf)
            theirs = ask(_fit(name, fixed))
        np.testing.assert_allclose(ask(model), theirs, rtol=2e-6, err_msg=what)


@pytest.mark.parametrize("name", LAWS)
def test_the_searches_give_the_same_with_nothing_held(name, monkeypatch):
    _the_same(monkeypatch, name, None)


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize("name", LAWS)
def test_the_searches_give_the_same_with_one_held(name, which, monkeypatch):
    free = _fit(name)
    names = _names(free)
    if which >= len(names):
        pytest.skip("as many parameters as it has were held")
    held = {names[which]: _near(free, names[which])}
    _the_same(monkeypatch, name, held)


@pytest.mark.parametrize("held", ["beta", "coef_0"])
def test_covariates_far_from_0(held):
    """The bounds are the same wherever the covariates have their 0."""
    fixed = {held: {"beta": 2.0, "coef_0": 0.4}[held]}
    near, far = (_fit("WeibullPH", fixed, far) for far in (0.0, 1000.0))
    for ask in (
        lambda m, z: m.cb([9.0], [[z]], on="sf", method="lr"),
        lambda m, z: m.quantile_cb([0.2], [[z]], method="lr"),
    ):
        np.testing.assert_allclose(ask(far, 1001.5), ask(near, 1.5), 1e-7)


def test_a_place_held_at_covariates_of_0_is_held_there():
    """The search's own baseline can be at other covariates."""
    model = _fit("WeibullPH", {"alpha": 25.0}, 3.0)
    found = lr_search(model, False).solved()
    assert model.param_cb("beta", method="lr")[0] > 0
    if found is not None:
        theta = found.region.theta_of(np.zeros(found.region.p))
        assert np.exp(-theta[1] / theta[0]) == pytest.approx(25.0, rel=1e-9)


def test_no_unit_seen_to_fail_is_enough_with_the_shape_held(monkeypatch):
    """The shape cannot go to 0 then."""
    rng = np.random.default_rng(2)
    Z = np.repeat([[0.0], [1.0]], 15, axis=0)
    x = 10 * rng.weibull(2, 30) + 1
    c = np.where(rng.random(30) < 0.5, 1, -1)

    def fit(fixed=None):
        return surv.WeibullPH.fit(x, Z=Z, c=c, fixed=fixed)

    held = fit({"beta": 2.0})
    assert lr_search(held, True).solved() is not None
    ours = held.param_cb("coef_0", method="lr")
    monkeypatch.setattr(direct, "_LEAST_CRIT", np.inf)
    theirs = fit({"beta": 2.0}).param_cb("coef_0", method="lr")
    np.testing.assert_allclose(ours, theirs, rtol=2e-6)


@pytest.mark.parametrize("alpha_ci", [0.2, 0.01, 1e-8])
def test_an_end_in_50_digits(alpha_ci):
    """Failures of a Weibull with its coefficient held: the end of the shape is
    where the highest log-likelihood over the scale, worked out by hand, is as
    low as the level allows."""
    x, Z = [3.0, 1.0, 2.0, 8.0, 5.0, 4.0], [0, 1, 0, 0, 1, 0]
    model = surv.WeibullPH.fit(x, Z=[[z] for z in Z], fixed={"coef_0": 0.7})
    found = lr_search(model, True).solved()
    crit = critical_value(alpha_ci, "two-sided")
    ends = found.parameter("beta", crit, (True, True))
    with mp.workdps(50):

        def top(b):
            # (the best rate has as many failures expected as there were)
            total = sum(
                mp.mpf(v) ** b * mp.exp(mp.mpf(0.7) * z) for v, z in zip(x, Z)
            )
            rate = len(x) / total
            logs = sum(mp.log(v) for v in x)
            return len(x) * mp.log(rate * b) + (b - 1) * logs - len(x)

        best = mp.findroot(lambda b: mp.diff(top, b), 1.5)
        for end in ends:
            true = mp.findroot(
                lambda b: 2 * (top(best) - top(b)) - mp.mpf(crit), end
            )
            assert abs(true - end) < 1e-8 * abs(end - best)


@pytest.mark.parametrize("alpha_ci", [0.2, 0.01, 1e-8])
def test_an_exponentials_end_in_50_digits(alpha_ci):
    """Two groups under one shape: the rate of the first by itself."""
    x, Z = [3.0, 1.0, 2.0, 8.0, 5.0, 4.0], [0, 1, 0, 0, 1, 0]
    model = surv.ExponentialPH.fit(x, Z=[[z] for z in Z])
    found = lr_search(model, True).solved()
    crit = critical_value(alpha_ci, "two-sided")
    ends = found.parameter("failure_rate", crit, (True, True))
    with mp.workdps(50):
        n, total = 4, mp.mpf(17)

        def falls(rate):
            return 2 * (rate * total - n - n * mp.log(rate * total / n))

        for end in ends:
            true = mp.findroot(lambda r: falls(r) - mp.mpf(crit), end)
            assert abs(true - end) < 1e-8 * abs(end - n / total)


@pytest.mark.parametrize(
    "fitter, more",
    [
        # covariates on the spread, and a link that is not the place's own
        (Distributional(surv.Normal), {}),
        (Distributional(surv.Normal, covariates={"sigma": [0]}), {}),
        # a factor on ages that are not on a log scale
        (surv.AFT(surv.Normal), {}),
        (surv.WeibullPH, {"fixed": {"beta": 2.0}, "tl": 1.0}),
    ],
)
def test_what_the_page_says_nothing_of_is_searched_for(fitter, more):
    x = [5.0, 7, 9, 12, 13, 15, 18, 21]
    model = fitter.fit(x, Z=[[0.0], [1.0]] * 4, **more)
    assert direct.for_regression(lr_search(model, True)) is None
